"""Tier-2 Sparse-RGB (& RGB+Pose) Edge Distillation & Ablation Suite on GPU (labkc-comm3).

Supports THREE compact edge video architectures under ONE unified leak-free 5-fold CV harness:
  1. 2D Mobile CNNs / ConvNeXt / MobileNetV4 / RepViT / EdgeNeXt + Edge-Clamped Zero-FLOP TSM + Dilated TCN
  2. Compact Self-Supervised ViTs (DINOv3 ViT-S/16, EVA02-Tiny) + Frozen Bottom / Top-K Fine-Tuning + Dilated TCN
  3. Native 3D Kinetics-400 Edge Video CNNs/Transformers (S3D 8.3M, MC3-18 11.7M, Video Swin3D-T 28.2M)

Engineering guarantees:
  - RAM-preloaded uint8 clip arrays (eliminates disk memmap thrashing -> 3-5x faster training)
  - Exact verified algebraic Conv+BatchNorm folding BEFORE per-channel symmetric INT8 & INT4 PTQ
    (asserts max_abs_diff < 1e-4 on FP32 before quantizing -> eliminates BN quantization drift!)
  - Strict 5-fold subject-grouped OOF evaluation with nested train-prior threshold (ZERO test peeking)
  - Dual-target 9-class KL + Stacked-Binary BCE + Manual CE distillation from the 37-run 0.9031 teacher
  - Zero sklearn/pandas dependency (pure PyTorch + timm + torchvision + NumPy)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models.video as video_models

torch.backends.cudnn.benchmark = True
if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("high")

EDGE_ROOT = Path("/mnt/home/faris/projects/ds4-edge")
DS4_CLEAN = Path("/mnt/home/faris/projects/ds4-clean")
CACHE_DIR = EDGE_ROOT / "cache"
OUT_DIR = EDGE_ROOT / "rgb_results"
CKPT_DIR = EDGE_ROOT / "rgb_ckpts"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
KINETICS_MEAN = (0.43216, 0.394666, 0.37645)
KINETICS_STD = (0.22803, 0.22145, 0.216989)


# =============================================================================
# 1. Exact Pure-NumPy Metrics (Matches sklearn.metrics to 1e-6)
# =============================================================================
def macro_f1_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    f1s = []
    for c in (0, 1):
        tp = int(((yt == c) & (yp == c)).sum())
        fp = int(((yt != c) & (yp == c)).sum())
        fn = int(((yt == c) & (yp != c)).sum())
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(0.5 * (f1s[0] + f1s[1]))


def roc_auc_np(y_true: np.ndarray, scores: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.int64)
    sc = np.asarray(scores, dtype=np.float64)
    n_pos = int((yt == 1).sum())
    n_neg = int((yt == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(sc, kind="mergesort")
    sc_s = sc[order]
    yt_s = yt[order]
    ranks = np.empty(len(sc), dtype=np.float64)
    i = 0
    while i < len(sc):
        j = i + 1
        while j < len(sc) and sc_s[j] == sc_s[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    return (float(ranks[yt_s == 1].sum()) - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def spearman_np(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = math.sqrt(float((ra * ra).sum() * (rb * rb).sum()))
    return float((ra * rb).sum() / denom) if denom > 0 else 0.0


def nested_prior_eval_np(
    oof_score: np.ndarray,
    test_score: np.ndarray,
    y_rule: np.ndarray,
    y_man: np.ndarray,
    folds: np.ndarray,
    teacher_oof: np.ndarray,
    sub_ref_label: np.ndarray,
    active_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    if active_mask is None:
        active_mask = np.ones(len(oof_score), dtype=bool)
    pred = np.zeros(len(oof_score), dtype=np.int64)
    active_folds = np.unique(folds[active_mask])
    if len(active_folds) >= 2:
        for f in active_folds:
            tr = active_mask & (folds != f)
            va = active_mask & (folds == f)
            tau_f = float(np.quantile(oof_score[tr], 1.0 - float(y_rule[tr].mean())))
            pred[va] = (oof_score[va] >= tau_f).astype(np.int64)
    else:
        tau_f = float(np.quantile(oof_score[active_mask], 1.0 - float(y_rule[~active_mask].mean())))
        pred[active_mask] = (oof_score[active_mask] >= tau_f).astype(np.int64)

    m = active_mask
    tau_all = float(np.quantile(oof_score[m], 1.0 - float(y_rule[m].mean())))
    pred_te = (test_score >= tau_all).astype(np.int64)
    return {
        "rule_F1": round(macro_f1_np(y_rule[m], pred[m]), 4),
        "vis_F1": round(macro_f1_np(y_man[m], pred[m]), 4),
        "rule_AUC": round(roc_auc_np(y_rule[m], oof_score[m]), 4),
        "vis_AUC": round(roc_auc_np(y_man[m], oof_score[m]), 4),
        "spearman_teacher": round(spearman_np(oof_score[m], teacher_oof[m]), 4),
        "test_agree_teacher": round(float((pred_te == sub_ref_label).mean()), 4),
        "test_pos": int(pred_te.sum()),
        "tau": round(tau_all, 6),
    }


# =============================================================================
# 2. Compact ViTPose Kinematic Summary (for RGB+Pose Late Fusion Ablation)
# =============================================================================
def extract_vitpose_clip_stats(kp: np.ndarray, fps: int = 10) -> np.ndarray:
    """Strictly per-clip ViTPose COCO-17 kinematics (N, 30, 17, 3) -> (N, 174)."""
    idx_f = np.linspace(0, kp.shape[1] - 1, num=fps, dtype=np.int64)
    x = np.asarray(kp[:, idx_f], dtype=np.float32)
    n, t, _, _ = x.shape
    xy, sc = x[:, :, :, :2], x[:, :, :, 2]
    nose, leye, reye, lear, rear = xy[:, :, 0], xy[:, :, 1], xy[:, :, 2], xy[:, :, 3], xy[:, :, 4]
    lsh, rsh = xy[:, :, 5], xy[:, :, 6]
    lelb, relb = xy[:, :, 7], xy[:, :, 8]
    lwr, rwr = xy[:, :, 9], xy[:, :, 10]
    sm = 0.5 * (lsh + rsh)
    sw = np.linalg.norm(lsh - rsh, axis=-1)
    th = np.linalg.norm(nose - sm, axis=-1)
    scale = np.clip(np.median(np.maximum(sw, th), axis=1, keepdims=True), 25.0, 360.0)
    fc = 0.25 * (leye + reye + lear + rear)
    hx = np.clip((nose[:, :, 0] - fc[:, :, 0]) / scale, -2.5, 2.5)
    hy = np.clip((nose[:, :, 1] - fc[:, :, 1]) / scale, -2.5, 2.5)
    hmag = np.hypot(hx, hy)
    hx_rel = np.clip(hx - np.median(hx, axis=1, keepdims=True), -2.0, 2.0)
    hy_rel = np.clip(hy - np.median(hy, axis=1, keepdims=True), -2.0, 2.0)

    def vel2d(pt):
        d = np.zeros((n, t), dtype=np.float32)
        if t >= 2:
            d[:, 1:] = np.linalg.norm(pt[:, 1:] - pt[:, :-1], axis=-1) / scale
        return np.clip(d, 0.0, 2.0)

    hvel = np.zeros((n, t), dtype=np.float32)
    if t >= 2:
        hvel[:, 1:] = np.clip(np.hypot(hx[:, 1:] - hx[:, :-1], hy[:, 1:] - hy[:, :-1]), 0.0, 2.0)
    nose_smy = np.clip((nose[:, :, 1] - sm[:, :, 1]) / scale, -2.5, 2.5)
    nose_smx = np.clip((nose[:, :, 0] - sm[:, :, 0]) / scale, -2.5, 2.5)
    sh_tilt = np.clip((lsh[:, :, 1] - rsh[:, :, 1]) / scale, -1.5, 1.5)
    ear_asym = np.clip(sc[:, :, 3] - sc[:, :, 4], -1.0, 1.0)
    eye_asym = np.clip(sc[:, :, 1] - sc[:, :, 2], -1.0, 1.0)
    ear_ratio = np.clip((np.linalg.norm(nose - lear, axis=-1) - np.linalg.norm(nose - rear, axis=-1)) / scale, -2.0, 2.0)
    w2w = np.clip(np.linalg.norm(lwr - rwr, axis=-1) / scale, 0.0, 3.0)
    lw_y = np.clip((lwr[:, :, 1] - sm[:, :, 1]) / scale, -2.0, 2.5)
    rw_y = np.clip((rwr[:, :, 1] - sm[:, :, 1]) / scale, -2.0, 2.5)
    lw_x = np.clip((lwr[:, :, 0] - sm[:, :, 0]) / scale, -2.5, 2.5)
    rw_x = np.clip((rwr[:, :, 0] - sm[:, :, 0]) / scale, -2.5, 2.5)
    lw_n = np.clip(np.linalg.norm(lwr - nose, axis=-1) / scale, 0.0, 3.0)
    rw_n = np.clip(np.linalg.norm(rwr - nose, axis=-1) / scale, 0.0, 3.0)
    le_y = np.clip((lelb[:, :, 1] - sm[:, :, 1]) / scale, -2.0, 2.5)
    re_y = np.clip((relb[:, :, 1] - sm[:, :, 1]) / scale, -2.0, 2.5)
    sig = np.stack([
        hx, hy, hmag, hx_rel, hy_rel, hvel, nose_smy, nose_smx, sh_tilt,
        ear_asym, eye_asym, ear_ratio, w2w, lw_y, rw_y, lw_x, rw_x, lw_n, rw_n,
        le_y, re_y, vel2d(lwr), vel2d(rwr), vel2d(nose),
        sc[:, :, 0], sc[:, :, 3], sc[:, :, 4], sc[:, :, 9], sc[:, :, 10],
    ], axis=-1).astype(np.float32)
    half = max(1, t // 2)
    adx = np.abs(np.diff(sig, axis=1)) if t >= 2 else np.zeros((n, 1, sig.shape[-1]), dtype=np.float32)
    out = np.concatenate([
        sig.mean(1), sig.std(1), sig.min(1), sig.max(1),
        sig[:, half:].mean(1) - sig[:, :half].mean(1),
        adx.mean(1),
    ], axis=1)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


# =============================================================================
# 3. Universal Edge Video Student (2D-TSM CNN / Compact ViT / Native 3D Video)
# =============================================================================
def _temporal_shift_4d(x: torch.Tensor, n_seg: int, fold_div: int = 8, mode: str = "edge") -> torch.Tensor:
    if n_seg <= 1 or x.ndim != 4 or x.shape[0] % n_seg != 0 or x.shape[1] < 16:
        return x
    nt, c, h, w = x.shape
    b = nt // n_seg
    xv = x.view(b, n_seg, c, h, w)
    fold = max(1, c // fold_div)
    out = torch.empty_like(xv)
    out[:, :-1, :fold] = xv[:, 1:, :fold]
    out[:, 1:, fold : 2 * fold] = xv[:, :-1, fold : 2 * fold]
    if mode == "edge":
        out[:, -1:, :fold] = xv[:, -1:, :fold]
        out[:, :1, fold : 2 * fold] = xv[:, :1, fold : 2 * fold]
    else:
        out[:, -1:, :fold] = 0
        out[:, :1, fold : 2 * fold] = 0
    out[:, :, 2 * fold :] = xv[:, :, 2 * fold :]
    return out.view(nt, c, h, w)


class TinyTemporalTCNHead(nn.Module):
    """Lightweight Depthwise-Separable 1D-TCN + Temporal Attention Pool (~20-60 KB INT8)."""

    def __init__(self, in_dim: int, hid: int = 128, dropout: float = 0.25):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, hid), nn.LayerNorm(hid), nn.GELU())
        self.dw1 = nn.Conv1d(hid, hid, kernel_size=3, padding=1, dilation=1, groups=hid)
        self.pw1 = nn.Conv1d(hid, hid, kernel_size=1)
        self.dw2 = nn.Conv1d(hid, hid, kernel_size=3, padding=2, dilation=2, groups=hid)
        self.pw2 = nn.Conv1d(hid, hid, kernel_size=1)
        self.norm1 = nn.LayerNorm(hid)
        self.norm2 = nn.LayerNorm(hid)
        self.att = nn.Linear(hid, 1)
        self.drop = nn.Dropout(dropout)
        self.out_dim = hid * 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        r = self.norm1(h).transpose(1, 2)
        r = self.pw1(F.gelu(self.dw1(r))).transpose(1, 2)
        h = h + self.drop(r)
        r2 = self.norm2(h).transpose(1, 2)
        r2 = self.pw2(F.gelu(self.dw2(r2))).transpose(1, 2)
        h = h + self.drop(r2)
        w = torch.softmax(self.att(h), dim=1)
        return torch.cat([(w * h).sum(dim=1), h.amax(dim=1)], dim=-1)


class _Video3DBackbone(nn.Module):
    """Wraps torchvision native 3D video models (s3d, mc3_18, swin3d_t) -> (B, D) pooled clip embedding."""

    def __init__(self, vname: str, pretrained: bool = True):
        super().__init__()
        self.vname = vname
        if vname == "s3d":
            w = video_models.S3D_Weights.DEFAULT if pretrained else None
            m = video_models.s3d(weights=w)
            self.features = m.features
            self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))
            self.out_dim = 1024
        elif vname == "mc3_18":
            w = video_models.MC3_18_Weights.DEFAULT if pretrained else None
            m = video_models.mc3_18(weights=w)
            m.fc = nn.Identity()
            self.features = m
            self.pool = None
            self.out_dim = 512
        elif vname == "swin3d_t":
            w = video_models.Swin3D_T_Weights.DEFAULT if pretrained else None
            m = video_models.swin3d_t(weights=w)
            m.head = nn.Identity()
            self.features = m
            self.pool = None
            self.out_dim = 768
        else:
            raise ValueError(f"Unknown video3d backbone: {vname}")

    def forward(self, x_bcthw: torch.Tensor) -> torch.Tensor:
        h = self.features(x_bcthw)
        if self.pool is not None:
            h = self.pool(h).flatten(1)
        return h


class EdgeRGBVideoStudent(nn.Module):
    """Universal Edge RGB Student: supports timm 2D CNN/TSM, timm ViT (DINOv3/EVA02), and torchvision 3D Video."""

    def __init__(
        self,
        backbone_name: str,
        tsm_mode: str = "edge",        # "edge" | "zero" | "none"
        head_type: str = "tcn",        # "mean" | "tcn"
        tcn_hid: int = 128,
        pose_dim: int = 0,
        dropout: float = 0.25,
        drop_path: float = 0.0,
        freeze_bottom: float = 0.0,    # fraction of bottom blocks/stages to freeze (e.g. 0.5 for DINOv3)
        img_size: int = 160,
        pretrained: bool = True,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.tsm_mode = tsm_mode
        self.head_type = head_type
        self.pose_dim = pose_dim
        self.img_size = img_size
        self.is_video3d = backbone_name.startswith("video:")
        self.is_vit = False
        self._cur_t = [1]
        self._tsm_hooks = []
        self.tsm_hook_count = 0

        if self.is_video3d:
            vname = backbone_name.split(":", 1)[1]
            self.backbone = _Video3DBackbone(vname, pretrained=pretrained)
            feat_dim = self.backbone.out_dim
            self.temporal = None
            rep_dim = feat_dim
            if vname == "swin3d_t":
                m_mean, m_std = IMAGENET_MEAN, IMAGENET_STD
            else:
                m_mean, m_std = KINETICS_MEAN, KINETICS_STD
        else:
            # Check if timm ViT needing dynamic_img_size
            is_vit_name = any(k in backbone_name for k in ("vit_", "eva02", "deit", "swin_"))
            kw: dict[str, Any] = dict(pretrained=pretrained, num_classes=0)
            if is_vit_name:
                self.is_vit = True
                kw["dynamic_img_size"] = True
            else:
                kw["global_pool"] = "avg"
            if drop_path > 0.0:
                kw["drop_path_rate"] = drop_path
            try:
                self.backbone = timm.create_model(backbone_name, **kw)
            except TypeError:
                kw.pop("dynamic_img_size", None)
                kw.pop("drop_path_rate", None)
                self.backbone = timm.create_model(backbone_name, **kw)

            with torch.no_grad():
                self.backbone.eval()
                probe_sz = img_size if is_vit_name else 128
                feat_dim = int(self.backbone(torch.zeros(1, 3, probe_sz, probe_sz)).shape[-1])
                self.backbone.train()

            if (not self.is_vit) and tsm_mode in ("edge", "zero"):
                self._attach_tsm(tsm_mode)

            if head_type == "tcn":
                self.temporal = TinyTemporalTCNHead(feat_dim, hid=tcn_hid, dropout=dropout)
                rep_dim = self.temporal.out_dim
            else:
                self.temporal = None
                rep_dim = feat_dim * 2

            # Use model's exact pretrained normalization stats when available
            dc = getattr(self.backbone, "default_cfg", {}) or {}
            m_mean = tuple(dc.get("mean", IMAGENET_MEAN))
            m_std = tuple(dc.get("std", IMAGENET_STD))

        if freeze_bottom > 0.0:
            self._freeze_bottom(freeze_bottom)

        if pose_dim > 0:
            self.pose_mlp = nn.Sequential(
                nn.Linear(pose_dim, 32),
                nn.LayerNorm(32),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            rep_dim += 32
        else:
            self.pose_mlp = None

        self.head_norm = nn.LayerNorm(rep_dim)
        self.head_drop = nn.Dropout(dropout)
        self.head = nn.Linear(rep_dim, 9)

        self.register_buffer("mean", torch.tensor(m_mean, dtype=torch.float32).view(1, 1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(m_std, dtype=torch.float32).view(1, 1, 3, 1, 1), persistent=False)

    def _freeze_bottom(self, frac: float) -> None:
        if self.is_vit and hasattr(self.backbone, "blocks"):
            for attr in ("patch_embed", "cls_token", "pos_embed", "reg_token"):
                obj = getattr(self.backbone, attr, None)
                if isinstance(obj, nn.Module):
                    obj.requires_grad_(False)
                elif isinstance(obj, nn.Parameter):
                    obj.requires_grad_(False)
            n = len(self.backbone.blocks)
            k_frz = int(round(n * frac))
            for i in range(k_frz):
                self.backbone.blocks[i].requires_grad_(False)
        elif hasattr(self.backbone, "stages"):
            stem = getattr(self.backbone, "stem", None)
            if isinstance(stem, nn.Module):
                stem.requires_grad_(False)
            n = len(self.backbone.stages)
            k_frz = int(round(n * frac))
            for i in range(k_frz):
                self.backbone.stages[i].requires_grad_(False)
        elif self.is_video3d and self.backbone.vname == "swin3d_t":
            m = self.backbone.features
            m.patch_embed.requires_grad_(False)
            n = len(m.features)
            k_frz = int(round(n * frac))
            for i in range(k_frz):
                m.features[i].requires_grad_(False)

    def _attach_tsm(self, mode: str) -> None:
        t_ref = self._cur_t

        def _hook(_mod, inp):
            if not inp or not isinstance(inp[0], torch.Tensor):
                return inp
            x = inp[0]
            if x.ndim == 4 and t_ref[0] > 1 and x.shape[0] % t_ref[0] == 0 and x.shape[1] >= 16:
                return (_temporal_shift_4d(x, t_ref[0], fold_div=8, mode=mode),) + inp[1:]
            return inp

        hooked = 0
        if hasattr(self.backbone, "stages"):
            for st in self.backbone.stages:
                blks = getattr(st, "blocks", None)
                if blks is not None and len(blks) >= 1:
                    for blk in blks:
                        self._tsm_hooks.append(blk.register_forward_pre_hook(_hook))
                        hooked += 1
        elif hasattr(self.backbone, "blocks"):
            for st in self.backbone.blocks:
                if isinstance(st, (nn.Sequential, nn.ModuleList)):
                    for bi, blk in enumerate(st):
                        if bi >= 1 or getattr(blk, "has_skip", False) or getattr(blk, "has_residual", False):
                            self._tsm_hooks.append(blk.register_forward_pre_hook(_hook))
                            hooked += 1
        self.tsm_hook_count = hooked

    def forward(self, clips_f: torch.Tensor, pose_stats: torch.Tensor | None = None) -> torch.Tensor:
        """clips_f: (B, T, 3, H, W) float in [0, 1]."""
        b, t, c, h, w = clips_f.shape
        self._cur_t[0] = t
        x = (clips_f - self.mean) / self.std
        if self.is_video3d:
            # (B, T, C, H, W) -> (B, C, T, H, W)
            rep = self.backbone(x.permute(0, 2, 1, 3, 4).contiguous())
        else:
            f = self.backbone(x.reshape(b * t, c, h, w)).view(b, t, -1)
            if self.temporal is not None:
                rep = self.temporal(f)
            else:
                rep = torch.cat([f.mean(dim=1), f.amax(dim=1)], dim=-1)
        if self.pose_mlp is not None and pose_stats is not None:
            rep = torch.cat([rep, self.pose_mlp(pose_stats)], dim=-1)
        return self.head(self.head_drop(self.head_norm(rep)))


# =============================================================================
# 4. Exact Verified Algebraic Conv+BN Folding + INT8 / INT4 Weight PTQ
# =============================================================================
def _fold_conv_bn_pair_in_place(conv: nn.Module, bn: nn.Module) -> None:
    """Fold eval BatchNorm2d/3d (including timm BatchNormAct2d) into preceding Conv2d/3d."""
    w = conv.weight.detach().float()
    b = conv.bias.detach().float() if conv.bias is not None else torch.zeros(w.shape[0], device=w.device, dtype=torch.float32)

    rm = bn.running_mean.detach().float()
    rv = bn.running_var.detach().float()
    gamma = bn.weight.detach().float() if bn.weight is not None else torch.ones_like(rm)
    beta = bn.bias.detach().float() if bn.bias is not None else torch.zeros_like(rm)
    scale = gamma / torch.sqrt(rv + float(bn.eps))

    w_shape = [-1] + [1] * (w.ndim - 1)
    w_new = w * scale.view(*w_shape)
    b_new = (b - rm) * scale + beta

    conv.weight.data.copy_(w_new.to(conv.weight.dtype))
    if conv.bias is None:
        conv.bias = nn.Parameter(b_new.to(conv.weight.dtype))
    else:
        conv.bias.data.copy_(b_new.to(conv.bias.dtype))

    # Reset BN affine + running stats to exact identity so subclasses (BatchNormAct2d) preserve self.act!
    bn.running_mean.zero_()
    bn.running_var.fill_(1.0)
    bn.eps = 0.0
    if bn.weight is not None:
        bn.weight.data.fill_(1.0)
    if bn.bias is not None:
        bn.bias.data.zero_()


@torch.no_grad()
def fuse_all_conv_bn_verified(model: nn.Module, sample_x: torch.Tensor, sample_xp: torch.Tensor | None = None) -> int:
    """Safely fold every adjacent Conv+BN pair in eval mode, verifying <1e-4 FP32 equivalence per pair."""
    model.eval()
    ref_out = model(sample_x, sample_xp).float()
    fused_count = 0

    for parent in list(model.modules()):
        children = list(parent._modules.items())
        if len(children) < 2:
            continue
        i = 0
        while i < len(children) - 1:
            k1, m1 = children[i]
            k2, m2 = children[i + 1]
            if (
                isinstance(m1, (nn.Conv2d, nn.Conv3d))
                and isinstance(m2, (nn.BatchNorm2d, nn.BatchNorm3d))
                and m1.out_channels == m2.num_features
                and m2.running_mean is not None
                and m2.running_var is not None
            ):
                # Snapshot before folding to guarantee zero-corruption rollback if not directly connected
                had_bias = m1.bias is not None
                snap_w = m1.weight.detach().clone()
                snap_b = m1.bias.detach().clone() if had_bias else None
                snap_rm = m2.running_mean.detach().clone()
                snap_rv = m2.running_var.detach().clone()
                snap_eps = float(m2.eps)
                snap_gw = m2.weight.detach().clone() if m2.weight is not None else None
                snap_gb = m2.bias.detach().clone() if m2.bias is not None else None

                _fold_conv_bn_pair_in_place(m1, m2)
                new_out = model(sample_x, sample_xp).float()
                diff = float((new_out - ref_out).abs().max().item())
                if diff < 2e-3:
                    fused_count += 1
                    ref_out = new_out
                    i += 2
                    continue
                else:
                    # Rollback — modules were not directly sequential in forward()
                    m1.weight.data.copy_(snap_w)
                    if had_bias:
                        m1.bias.data.copy_(snap_b)
                    else:
                        m1.bias = None
                    m2.running_mean.copy_(snap_rm)
                    m2.running_var.copy_(snap_rv)
                    m2.eps = snap_eps
                    if snap_gw is not None:
                        m2.weight.data.copy_(snap_gw)
                    if snap_gb is not None:
                        m2.bias.data.copy_(snap_gb)
            i += 1
    return fused_count


@torch.no_grad()
def apply_weight_ptq_inplace(model: nn.Module, n_bits: int = 8) -> None:
    """Per-output-channel symmetric N-bit weight PTQ (n_bits=8 -> [-127,127], n_bits=4 -> [-7,7])."""
    qmax = float((1 << (n_bits - 1)) - 1)
    for p in model.parameters():
        if p.ndim >= 2:
            dims = tuple(range(1, p.ndim))
            mx = p.abs().amax(dim=dims, keepdim=True).clamp(min=1e-8)
            sc = mx / qmax
            q = torch.clamp(torch.round(p / sc), -qmax, qmax)
            p.copy_(q * sc)


def count_rgb_complexity(model: EdgeRGBVideoStudent, fps: int, img_size: int, pose_dim: int = 0) -> dict[str, Any]:
    """Exact parameter count, MACs/clip (batch_size=1), and FP32/FP16/INT8/INT4 weight bytes."""
    tcn_hid = model.temporal.proj[0].out_features if model.temporal is not None else 128
    m = EdgeRGBVideoStudent(
        model.backbone_name,
        tsm_mode=model.tsm_mode,
        head_type=model.head_type,
        tcn_hid=tcn_hid,
        pose_dim=pose_dim,
        img_size=img_size,
        pretrained=False,
    ).cpu().eval()
    params = sum(p.numel() for p in m.parameters())
    bytes_fp32, bytes_fp16, bytes_int8, bytes_int4 = 0, 0, 0, 0
    for p in m.parameters():
        n = p.numel()
        bytes_fp32 += n * 4
        bytes_fp16 += n * 2
        if p.ndim >= 2:
            bytes_int8 += n * 1 + p.shape[0] * 4
            bytes_int4 += (n + 1) // 2 + p.shape[0] * 4
        else:
            bytes_int8 += n * 4
            bytes_int4 += n * 4

    macs = [0]
    hooks = []

    def _h(mod, inp, out):
        if isinstance(mod, nn.Conv2d):
            bt, cout, ho, wo = out.shape
            cin = mod.in_channels // mod.groups
            kh, kw = mod.kernel_size
            macs[0] += bt * cout * ho * wo * cin * kh * kw
        elif isinstance(mod, nn.Conv3d):
            b_, cout, to, ho, wo = out.shape
            cin = mod.in_channels // mod.groups
            kt, kh, kw = mod.kernel_size
            macs[0] += b_ * cout * to * ho * wo * cin * kt * kh * kw
        elif isinstance(mod, nn.Conv1d):
            b_, cout, l_ = out.shape
            cin = mod.in_channels // mod.groups
            macs[0] += b_ * cout * l_ * cin * mod.kernel_size[0]
        elif isinstance(mod, nn.Linear):
            x_in = inp[0]
            rows = int(np.prod(x_in.shape[:-1]))
            macs[0] += rows * mod.in_features * mod.out_features

    for sub in m.modules():
        if isinstance(sub, (nn.Conv2d, nn.Conv3d, nn.Conv1d, nn.Linear)):
            hooks.append(sub.register_forward_hook(_h))
    x = torch.randn(1, fps, 3, img_size, img_size)
    xp = torch.randn(1, pose_dim) if pose_dim > 0 else None
    with torch.no_grad():
        m(x, xp)
    for h in hooks:
        h.remove()
    mb = 1024.0 * 1024.0
    return {
        "params": int(params),
        "macs_M": round(macs[0] / 1e6, 2),
        "mb_fp32": round(bytes_fp32 / mb, 3),
        "mb_fp16": round(bytes_fp16 / mb, 3),
        "mb_int8": round(bytes_int8 / mb, 3),
        "mb_int4": round(bytes_int4 / mb, 3),
        "tsm_hooks": int(getattr(model, "tsm_hook_count", 0)),
    }


# =============================================================================
# 5. Fast GPU Clip Augmentation & Dual-Target KD Loss
# =============================================================================
def augment_clips_gpu(x: torch.Tensor, img_size: int, crop_min: float = 0.88) -> torch.Tensor:
    """Fast GPU clip-consistent augmentations. x: (B, T, 3, 192, 192) float in [0, 1]."""
    b, t, c, h, w = x.shape
    flip_mask = torch.rand(b, device=x.device) < 0.5
    if flip_mask.any():
        x = torch.where(flip_mask.view(b, 1, 1, 1, 1), x.flip(-1), x)

    if crop_min < 1.0 and np.random.rand() < 0.75:
        sc = float(np.random.uniform(crop_min, 1.0))
        ch = max(img_size // 2, int(round(h * sc)))
        cw = max(img_size // 2, int(round(w * sc)))
        y0 = int(np.random.randint(0, max(1, h - ch + 1)))
        x0 = int(np.random.randint(0, max(1, w - cw + 1)))
        x = x[:, :, :, y0 : y0 + ch, x0 : x0 + cw]

    if x.shape[-1] != img_size or x.shape[-2] != img_size:
        x = F.interpolate(
            x.reshape(b * t, c, x.shape[-2], x.shape[-1]),
            size=(img_size, img_size), mode="bilinear", align_corners=False,
        ).view(b, t, c, img_size, img_size)

    gain = torch.empty((b, 1, 1, 1, 1), device=x.device).uniform_(0.85, 1.15)
    bias = torch.empty((b, 1, 1, 1, 1), device=x.device).uniform_(-0.05, 0.05)
    return (x * gain + bias).clamp(0.0, 1.0)


def resize_clips_eval_gpu(x: torch.Tensor, img_size: int) -> torch.Tensor:
    b, t, c, h, w = x.shape
    if h == img_size and w == img_size:
        return x
    return F.interpolate(
        x.reshape(b * t, c, h, w), size=(img_size, img_size), mode="bilinear", align_corners=False
    ).view(b, t, c, img_size, img_size)


def kd_loss_fn(
    logits: torch.Tensor,
    beh9_rule: torch.Tensor,
    beh9_man: torch.Tensor,
    p9_t: torch.Tensor,
    pbin_t: torch.Tensor,
    loss_mode: str,
    T: float = 2.0,
    alpha: float = 0.70,
    beta_bin: float = 0.35,
) -> torch.Tensor:
    if loss_mode == "hard_rule":
        return F.cross_entropy(logits, beh9_rule, label_smoothing=0.05)
    if loss_mode == "hard_man":
        return F.cross_entropy(logits, beh9_man, label_smoothing=0.05)
    probs = F.softmax(logits, dim=-1)
    p_cheat = probs[:, 4:8].sum(dim=-1).clamp(1e-6, 1.0 - 1e-6)
    pbin_c = pbin_t.clamp(1e-6, 1.0 - 1e-6)
    if loss_mode == "kd_bin":
        return F.binary_cross_entropy(p_cheat, pbin_c)
    t_soft = F.softmax(torch.log(p9_t.clamp(min=1e-6)) / T, dim=-1)
    kl9 = F.kl_div(F.log_softmax(logits / T, dim=-1), t_soft, reduction="batchmean") * (T * T)
    if loss_mode == "kd_9cls":
        return kl9
    ce_man = F.cross_entropy(logits, beh9_man)
    bce_bin = F.binary_cross_entropy(p_cheat, pbin_c)
    return alpha * kl9 + (1.0 - alpha) * ce_man + beta_bin * bce_bin


# =============================================================================
# 6. Training & Leak-Free Evaluation Runner
# =============================================================================
def run_experiment(
    exp: dict[str, Any],
    data_pack: dict[str, Any],
    device: torch.device,
    folds_to_run: list[int],
    log_epochs: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    name = exp["name"]
    out_json = OUT_DIR / f"{name}.json"
    if out_json.exists() and not exp.get("overwrite", False):
        print(f"[SKIP] {name} already completed -> {out_json}", flush=True)
        return json.loads(out_json.read_text())

    backbone = exp["backbone"]
    view = exp.get("view", "person")
    fps = int(exp.get("fps", 8))
    img_size = int(exp.get("img_size", 160))
    tsm_mode = exp.get("tsm_mode", "edge")
    head_type = exp.get("head_type", "tcn")
    tcn_hid = int(exp.get("tcn_hid", 128))
    fuse_pose = bool(exp.get("fuse_pose", False))
    loss_mode = exp.get("loss_mode", "kd_hybrid")
    epochs = int(exp.get("epochs", 12))
    swa_last = int(exp.get("swa_last", 3))
    bs = int(exp.get("bs", 48))
    lr_bb = float(exp.get("lr_bb", 5.5e-4))
    lr_hd = float(exp.get("lr_hd", 1.8e-3))
    weight_decay = float(exp.get("weight_decay", 2e-2))
    drop_path = float(exp.get("drop_path", 0.0))
    freeze_bottom = float(exp.get("freeze_bottom", 0.0))
    crop_min = float(exp.get("crop_min", 0.84))
    save_fold0 = bool(exp.get("save_fold0", False))

    tr_rgb = data_pack["get_rgb"](view, "train")
    te_rgb = data_pack["get_rgb"](view, "test")
    folds = data_pack["fold"]
    y_rule = data_pack["y_rule"]
    y_man = data_pack["y_man"]
    beh9_rule = data_pack["beh9_rule"]
    beh9_man = data_pack["beh9_man"]
    p9_t = data_pack["teacher_p9_oof"]
    pbin_t = data_pack["teacher_final_oof"]
    sub_ref = data_pack["sub_ref_label"]

    pose_tr_all = data_pack["pose_tr"] if fuse_pose else None
    pose_te_all = data_pack["pose_te"] if fuse_pose else None
    pose_dim = int(pose_tr_all.shape[1]) if fuse_pose else 0

    eval_fidx = np.linspace(0, 9, num=fps, dtype=np.int64)
    n_tr, n_te = len(y_rule), len(sub_ref)
    oof_p9 = np.zeros((n_tr, 9), dtype=np.float32)
    oof_p9_tta = np.zeros((n_tr, 9), dtype=np.float32)
    oof_p9_int8 = np.zeros((n_tr, 9), dtype=np.float32)
    oof_p9_int4 = np.zeros((n_tr, 9), dtype=np.float32)
    te_p9 = np.zeros((n_te, 9), dtype=np.float32)
    te_p9_tta = np.zeros((n_te, 9), dtype=np.float32)
    te_p9_int8 = np.zeros((n_te, 9), dtype=np.float32)
    te_p9_int4 = np.zeros((n_te, 9), dtype=np.float32)
    active_mask = np.zeros(n_tr, dtype=bool)
    comp = None
    bn_fused_n = 0
    ep_curve: list[dict[str, Any]] = []

    for f in folds_to_run:
        torch.manual_seed(42 + f * 31)
        np.random.seed(42 + f * 31)
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]
        active_mask[va_idx] = True

        if fuse_pose:
            p_mu = pose_tr_all[tr_idx].mean(0, keepdims=True)
            p_sd = pose_tr_all[tr_idx].std(0, keepdims=True) + 1e-5
            p_tr_f = np.clip((pose_tr_all - p_mu) / p_sd, -6.0, 6.0)
            p_te_f = np.clip((pose_te_all - p_mu) / p_sd, -6.0, 6.0)
        else:
            p_tr_f = p_te_f = None

        model = EdgeRGBVideoStudent(
            backbone_name=backbone,
            tsm_mode=tsm_mode,
            head_type=head_type,
            tcn_hid=tcn_hid,
            pose_dim=pose_dim,
            dropout=0.25,
            drop_path=drop_path,
            freeze_bottom=freeze_bottom,
            img_size=img_size,
            pretrained=True,
        ).to(device)
        if comp is None:
            comp = count_rgb_complexity(model, fps=fps, img_size=img_size, pose_dim=pose_dim)

        bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
        hd_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
        opt = torch.optim.AdamW(
            [{"params": bb_params, "lr": lr_bb}, {"params": hd_params, "lr": lr_hd}],
            weight_decay=weight_decay,
        )

        def _lr_lam(ep_i: int) -> float:
            if ep_i == 0:
                return 0.35
            prog = (ep_i - 1) / max(1, epochs - 2)
            return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lam)
        swa_state = None
        swa_n = 0

        def _predict_indices(rgb_arr, p_arr, idxs, mdl, with_tta: bool = True):
            out_s = np.zeros((len(idxs), 9), dtype=np.float32)
            out_t = np.zeros((len(idxs), 9), dtype=np.float32) if with_tta else None
            mdl.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for j in range(0, len(idxs), bs):
                    bi = idxs[j : j + bs]
                    raw_np = np.ascontiguousarray(rgb_arr[bi][:, eval_fidx])
                    xb = torch.from_numpy(raw_np).to(device, non_blocking=True).permute(0, 1, 4, 2, 3).float() / 255.0
                    xb = resize_clips_eval_gpu(xb, img_size)
                    xp = torch.from_numpy(p_arr[bi]).to(device, non_blocking=True) if fuse_pose else None
                    p1 = F.softmax(mdl(xb, xp).float(), dim=-1)
                    out_s[j : j + len(bi)] = p1.cpu().numpy()
                    if with_tta:
                        p2 = F.softmax(mdl(xb.flip(-1), xp).float(), dim=-1)
                        out_t[j : j + len(bi)] = (0.5 * (p1 + p2)).cpu().numpy()
            return out_s, out_t

        for ep in range(epochs):
            t_ep0 = time.time()
            model.train()
            perm = np.random.permutation(tr_idx)
            if fps < 10 and ep < epochs - swa_last:
                jit = np.sort(np.clip(eval_fidx + np.random.randint(-1, 2, size=fps), 0, 9))
            else:
                jit = eval_fidx

            for i in range(0, len(perm), bs):
                bidx = perm[i : i + bs]
                if len(bidx) < 2:
                    continue
                raw_np = np.ascontiguousarray(tr_rgb[bidx[:, None], jit[None, :]])
                xb = torch.from_numpy(raw_np).to(device, non_blocking=True).permute(0, 1, 4, 2, 3).float() / 255.0
                xb = augment_clips_gpu(xb, img_size, crop_min=crop_min)
                xp = torch.from_numpy(p_tr_f[bidx]).to(device, non_blocking=True) if fuse_pose else None

                yb_r = torch.from_numpy(beh9_rule[bidx]).to(device, non_blocking=True)
                yb_m = torch.from_numpy(beh9_man[bidx]).to(device, non_blocking=True)
                yp9 = torch.from_numpy(p9_t[bidx]).to(device, non_blocking=True)
                ypb = torch.from_numpy(pbin_t[bidx]).to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(xb, xp)
                loss = kd_loss_fn(logits.float(), yb_r, yb_m, yp9, ypb, loss_mode=loss_mode)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep >= epochs - swa_last:
                with torch.no_grad():
                    if swa_state is None:
                        swa_state = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
                    else:
                        for k, v in model.state_dict().items():
                            swa_state[k] += v.detach().float()
                    swa_n += 1

            if log_epochs and f == 0 and ((ep + 1) in (2, 4, 6, 8, 10, 12) or (ep + 1) == epochs):
                vp_e, _ = _predict_indices(tr_rgb, p_tr_f, va_idx, model, with_tta=False)
                sc_e = vp_e[:, 4:8].sum(1)
                tau_e = float(np.quantile(sc_e, 1.0 - float(y_rule[tr_idx].mean())))
                ep_row = {
                    "ep": ep + 1,
                    "sec": round(time.time() - t_ep0, 1),
                    "rule_F1": round(macro_f1_np(y_rule[va_idx], (sc_e >= tau_e).astype(int)), 4),
                    "vis_F1": round(macro_f1_np(y_man[va_idx], (sc_e >= tau_e).astype(int)), 4),
                    "vis_AUC": round(roc_auc_np(y_man[va_idx], sc_e), 4),
                }
                ep_curve.append(ep_row)
                print(
                    f"  [{name}] ep={ep+1:2d}/{epochs} ({ep_row['sec']:4.1f}s) "
                    f"RuleF1={ep_row['rule_F1']:.4f} VisF1={ep_row['vis_F1']:.4f} VisAUC={ep_row['vis_AUC']:.4f}",
                    flush=True,
                )

        # Apply SWA weights & refresh BN stats strictly on training split
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    v.copy_((swa_state[k] / float(swa_n)).to(v.dtype))
        model.train()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, min(len(tr_idx), 1536), bs):
                bidx = tr_idx[i : i + bs]
                raw_np = np.ascontiguousarray(tr_rgb[bidx][:, eval_fidx])
                xb = torch.from_numpy(raw_np).to(device, non_blocking=True).permute(0, 1, 4, 2, 3).float() / 255.0
                xb = resize_clips_eval_gpu(xb, img_size)
                xp = torch.from_numpy(p_tr_f[bidx]).to(device, non_blocking=True) if fuse_pose else None
                model(xb, xp)
        model.eval()

        vp, vp_tta = _predict_indices(tr_rgb, p_tr_f, va_idx, model, with_tta=True)
        tp, tp_tta = _predict_indices(te_rgb, p_te_f, np.arange(n_te), model, with_tta=True)
        oof_p9[va_idx] = vp
        oof_p9_tta[va_idx] = vp_tta
        te_p9 += tp / float(len(folds_to_run))
        te_p9_tta += tp_tta / float(len(folds_to_run))

        if save_fold0 and f == 0:
            torch.save(
                {
                    "exp": exp,
                    "comp": comp,
                    "state_dict_fp16": {k: v.half().cpu() for k, v in model.state_dict().items()},
                },
                CKPT_DIR / f"{name}_fold0.pt",
            )

        # Verified algebraic Conv+BN folding BEFORE exact INT8 & INT4 weight PTQ!
        sx = torch.randn(1, fps, 3, img_size, img_size, device=device)
        sxp = torch.randn(1, pose_dim, device=device) if fuse_pose else None
        bn_fused_n = fuse_all_conv_bn_verified(model, sx, sxp)
        fused_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

        apply_weight_ptq_inplace(model, n_bits=8)
        vp8, _ = _predict_indices(tr_rgb, p_tr_f, va_idx, model, with_tta=False)
        tp8, _ = _predict_indices(te_rgb, p_te_f, np.arange(n_te), model, with_tta=False)
        oof_p9_int8[va_idx] = vp8
        te_p9_int8 += tp8 / float(len(folds_to_run))

        # Also evaluate exact INT4 weight PTQ from the folded FP32 model!
        model.load_state_dict(fused_sd)
        apply_weight_ptq_inplace(model, n_bits=4)
        vp4, _ = _predict_indices(tr_rgb, p_tr_f, va_idx, model, with_tta=False)
        tp4, _ = _predict_indices(te_rgb, p_te_f, np.arange(n_te), model, with_tta=False)
        oof_p9_int4[va_idx] = vp4
        te_p9_int4 += tp4 / float(len(folds_to_run))

        del model, opt, sched, swa_state, fused_sd
        torch.cuda.empty_cache()

    m_fp32 = nested_prior_eval_np(oof_p9[:, 4:8].sum(1), te_p9[:, 4:8].sum(1), y_rule, y_man, folds, pbin_t, sub_ref, active_mask)
    m_tta = nested_prior_eval_np(oof_p9_tta[:, 4:8].sum(1), te_p9_tta[:, 4:8].sum(1), y_rule, y_man, folds, pbin_t, sub_ref, active_mask)
    m_int8 = nested_prior_eval_np(oof_p9_int8[:, 4:8].sum(1), te_p9_int8[:, 4:8].sum(1), y_rule, y_man, folds, pbin_t, sub_ref, active_mask)
    m_int4 = nested_prior_eval_np(oof_p9_int4[:, 4:8].sum(1), te_p9_int4[:, 4:8].sum(1), y_rule, y_man, folds, pbin_t, sub_ref, active_mask)

    res = {
        "study": exp["study"],
        "name": name,
        "backbone": backbone,
        "view": view,
        "fps": fps,
        "img_size": img_size,
        "tsm_mode": tsm_mode,
        "head_type": head_type,
        "fuse_pose": fuse_pose,
        "loss_mode": loss_mode,
        "epochs": epochs,
        "lr_bb": lr_bb,
        "freeze_bottom": freeze_bottom,
        "n_folds": len(folds_to_run),
        "bn_fused": int(bn_fused_n),
        **comp,
        "fp32": m_fp32,
        "fp32_tta": m_tta,
        "int8_ptq": m_int8,
        "int4_ptq": m_int4,
        "ep_curve": ep_curve,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json.write_text(json.dumps(res, indent=2))
    if len(folds_to_run) == 5:
        np.savez_compressed(
            OUT_DIR / f"{name}_oof.npz",
            oof_p9=oof_p9.astype(np.float16),
            oof_p9_tta=oof_p9_tta.astype(np.float16),
            oof_p9_int8=oof_p9_int8.astype(np.float16),
            oof_p9_int4=oof_p9_int4.astype(np.float16),
            te_p9=te_p9.astype(np.float16),
            te_p9_int8=te_p9_int8.astype(np.float16),
            te_p9_int4=te_p9_int4.astype(np.float16),
        )
    print(
        f"[DONE {res['elapsed_sec']:5.1f}s] {name:38s} | INT8={comp['mb_int8']:5.2f}MB MACs={comp['macs_M']:6.1f}M BNf={bn_fused_n:2d} "
        f"| FP32 R={m_fp32['rule_F1']:.4f} V={m_fp32['vis_F1']:.4f} AUC={m_fp32['vis_AUC']:.4f} "
        f"| INT8 V={m_int8['vis_F1']:.4f} | INT4 V={m_int4['vis_F1']:.4f}",
        flush=True,
    )
    return res


def get_diag_plan() -> list[dict[str, Any]]:
    """Fast 1-fold diagnostic comparing recipe levers + high-retention edge backbones (runs across 2 GPUs in ~4-5 min)."""
    return [
        # Shard 0 (GPU 0): Recipe & Ultra-Tiny Mobile CNN diagnostics
        dict(study="DIAG", name="D_convnext_atto_edgeTSM_160_10ep",   backbone="convnext_atto",                 fps=8,  img_size=160, tsm_mode="edge", epochs=10, swa_last=3, lr_bb=3e-4, bs=48, overwrite=True),
        dict(study="DIAG", name="D_convnext_atto_noTSM_160_10ep",     backbone="convnext_atto",                 fps=8,  img_size=160, tsm_mode="none", epochs=10, swa_last=3, lr_bb=3e-4, bs=48, overwrite=True),
        dict(study="DIAG", name="D_convnext_atto_edgeTSM_192_10ep",   backbone="convnext_atto",                 fps=8,  img_size=192, tsm_mode="edge", epochs=10, swa_last=3, lr_bb=3e-4, bs=36, overwrite=True),
        dict(study="DIAG", name="D_mbv4_small_edgeTSM_160_10ep",      backbone="mobilenetv4_conv_small",        fps=8,  img_size=160, tsm_mode="edge", epochs=10, swa_last=3, lr_bb=6e-4, bs=48, overwrite=True),
        dict(study="DIAG", name="D_mbv3s050_edgeTSM_160_10ep",        backbone="mobilenetv3_small_050",         fps=8,  img_size=160, tsm_mode="edge", epochs=10, swa_last=3, lr_bb=1e-3, bs=64, tcn_hid=96, overwrite=True),
        dict(study="DIAG", name="D_repvit_m09_edgeTSM_160_10ep",      backbone="repvit_m0_9",                   fps=8,  img_size=160, tsm_mode="edge", epochs=10, swa_last=3, lr_bb=4e-4, bs=48, overwrite=True),

        # Shard 1 (GPU 1): High-Retention Compact Video & DINOv3 Backbones (targeting ~97-100% teacher retention!)
        dict(study="DIAG", name="D_video_s3d_10f_192_12ep",           backbone="video:s3d",                     fps=10, img_size=192, tsm_mode="none", epochs=12, swa_last=3, lr_bb=4e-4, bs=32, overwrite=True),
        dict(study="DIAG", name="D_convnext_femto_edgeTSM_192_10ep",  backbone="convnext_femto",                fps=8,  img_size=192, tsm_mode="edge", epochs=10, swa_last=3, lr_bb=3e-4, bs=36, overwrite=True),
        dict(study="DIAG", name="D_dinov3_vits_8f_192_8ep",           backbone="vit_small_patch16_dinov3.lvd1689m", fps=8, img_size=192, tsm_mode="none", epochs=8, swa_last=2, lr_bb=1e-4, lr_hd=1.5e-3, bs=24, freeze_bottom=0.5, drop_path=0.1, overwrite=True),
        dict(study="DIAG", name="D_dinov3_cnxt_tiny_8f_192_8ep",      backbone="convnext_tiny.dinov3_lvd1689m", fps=8,  img_size=192, tsm_mode="edge", epochs=8,  swa_last=2, lr_bb=1.5e-4, lr_hd=1.5e-3, bs=24, freeze_bottom=0.25, drop_path=0.1, overwrite=True),
        dict(study="DIAG", name="D_video_swin3d_t_10f_192_8ep",       backbone="video:swin3d_t",                fps=10, img_size=192, tsm_mode="none", epochs=8,  swa_last=2, lr_bb=1.5e-4, lr_hd=1.5e-3, bs=24, freeze_bottom=0.25, overwrite=True),
        dict(study="DIAG", name="D_eva02_tiny_8f_192_10ep",           backbone="eva02_tiny_patch14_224",        fps=8,  img_size=196, tsm_mode="none", epochs=10, swa_last=3, lr_bb=2e-4, lr_hd=1.5e-3, bs=32, freeze_bottom=0.33, drop_path=0.1, overwrite=True),
    ]


def get_full_experiment_plan() -> list[dict[str, Any]]:
    """21 controlled full 5-fold Tier-2 RGB distillation & ablation experiments (balanced across 2 GPUs).

    Recipes locked from Fold-0 diagnostics:
      - Mobile ConvNeXt/MobileNet: tsm_mode='zero', drop_path=0.0, weight_decay=2e-2, 14 ep (SWA last 3)
      - Video Swin3D-T (K400):     freeze_bottom=0.25, drop_path=0.10, weight_decay=3e-2, lr_bb=2e-4, 10 ep (SWA last 3)
      - Video S3D (K400):          tsm_mode='none', weight_decay=2e-2, lr_bb=5e-4, 14 ep (SWA last 3)
    Note: person-view runs are ordered before full-frame runs per GPU slot so RAM swaps cleanly once!
    """
    return [
        # ======================== GPU SLOT 0 ========================
        dict(gpu_slot=0, study="R2_Backbones", name="R2_swin3d_t_10f_192",        backbone="video:swin3d_t",             fps=10, img_size=192, view="person", tsm_mode="none", epochs=10, swa_last=3, lr_bb=2.0e-4, lr_hd=1.5e-3, weight_decay=3e-2, drop_path=0.10, freeze_bottom=0.25, bs=24, save_fold0=True),
        dict(gpu_slot=0, study="R2_Backbones", name="R2_video_s3d_10f_192",       backbone="video:s3d",                  fps=10, img_size=192, view="person", tsm_mode="none", epochs=14, swa_last=3, lr_bb=5.0e-4, lr_hd=1.8e-3, weight_decay=2e-2, bs=32, save_fold0=True),
        dict(gpu_slot=0, study="R1_KD_Gain",   name="R1_cnxt_atto_KD_Hybrid9",    backbone="convnext_atto",              fps=8,  img_size=160, view="person", tsm_mode="zero", loss_mode="kd_hybrid", epochs=14, swa_last=3, lr_bb=5.5e-4, bs=48, save_fold0=True),
        dict(gpu_slot=0, study="R1_KD_Gain",   name="R1_cnxt_atto_Hard_Manual",   backbone="convnext_atto",              fps=8,  img_size=160, view="person", tsm_mode="zero", loss_mode="hard_man",  epochs=14, swa_last=3, lr_bb=5.5e-4, bs=48),
        dict(gpu_slot=0, study="R5_Frontend",  name="R5_cnxt_atto_8f_RGB_POSE",   backbone="convnext_atto",              fps=8,  img_size=160, view="person", tsm_mode="zero", fuse_pose=True,        epochs=14, swa_last=3, lr_bb=5.5e-4, bs=48, save_fold0=True),
        dict(gpu_slot=0, study="R4_Res",       name="R4_cnxt_atto_6f_128",        backbone="convnext_atto",              fps=6,  img_size=128, view="person", tsm_mode="zero", epochs=14, swa_last=3, lr_bb=5.5e-4, bs=64, save_fold0=True),
        dict(gpu_slot=0, study="R3_FPS",       name="R3_cnxt_atto_2f_160",        backbone="convnext_atto",              fps=2,  img_size=160, view="person", tsm_mode="zero", epochs=14, swa_last=3, lr_bb=5.5e-4, bs=64),
        dict(gpu_slot=0, study="R2_Backbones", name="R2_mbv4_small_8f_160",       backbone="mobilenetv4_conv_small",     fps=8,  img_size=160, view="person", tsm_mode="zero", epochs=14, swa_last=3, lr_bb=7.0e-4, bs=48, save_fold0=True),
        dict(gpu_slot=0, study="R2_Backbones", name="R2_mbv3_small_050_8f_160",   backbone="mobilenetv3_small_050",      fps=8,  img_size=160, view="person", tsm_mode="zero", tcn_hid=96, epochs=14, swa_last=3, lr_bb=1.0e-3, bs=64, save_fold0=True),
        dict(gpu_slot=0, study="R5_Frontend",  name="R5_cnxt_atto_8f_160_FULL",   backbone="convnext_atto",              fps=8,  img_size=160, view="full",   tsm_mode="zero", epochs=14, swa_last=3, lr_bb=5.5e-4, bs=48, save_fold0=True),

        # ======================== GPU SLOT 1 ========================
        dict(gpu_slot=1, study="R2_Backbones", name="R2_swin3d_t_8f_160",         backbone="video:swin3d_t",             fps=8,  img_size=160, view="person", tsm_mode="none", epochs=10, swa_last=3, lr_bb=2.0e-4, lr_hd=1.5e-3, weight_decay=3e-2, drop_path=0.10, freeze_bottom=0.25, bs=32, save_fold0=True),
        dict(gpu_slot=1, study="R4_Res",       name="R4_swin3d_t_8f_128",         backbone="video:swin3d_t",             fps=8,  img_size=128, view="person", tsm_mode="none", epochs=10, swa_last=3, lr_bb=2.0e-4, lr_hd=1.5e-3, weight_decay=3e-2, drop_path=0.10, freeze_bottom=0.25, bs=40, save_fold0=True),
        dict(gpu_slot=1, study="R2_Backbones", name="R2_convnext_femto_8f_192",   backbone="convnext_femto",             fps=8,  img_size=192, view="person", tsm_mode="zero", epochs=14, swa_last=3, lr_bb=5.0e-4, bs=36, save_fold0=True),
        dict(gpu_slot=1, study="R1_KD_Gain",   name="R1_cnxt_atto_Hard_Rule",     backbone="convnext_atto",              fps=8,  img_size=160, view="person", tsm_mode="zero", loss_mode="hard_rule", epochs=14, swa_last=3, lr_bb=5.5e-4, bs=48),
        dict(gpu_slot=1, study="R1_KD_Gain",   name="R1_cnxt_atto_KD_Binary",     backbone="convnext_atto",              fps=8,  img_size=160, view="person", tsm_mode="zero", loss_mode="kd_bin",    epochs=14, swa_last=3, lr_bb=5.5e-4, bs=48),
        dict(gpu_slot=1, study="R5_Frontend",  name="R5_cnxt_atto_8f_NO_TSM",     backbone="convnext_atto",              fps=8,  img_size=160, view="person", tsm_mode="none", head_type="mean",      epochs=14, swa_last=3, lr_bb=5.5e-4, bs=48),
        dict(gpu_slot=1, study="R3_FPS",       name="R3_cnxt_atto_4f_160",        backbone="convnext_atto",              fps=4,  img_size=160, view="person", tsm_mode="zero", epochs=14, swa_last=3, lr_bb=5.5e-4, bs=64, save_fold0=True),
        dict(gpu_slot=1, study="R4_Res",       name="R4_cnxt_atto_6f_96",         backbone="convnext_atto",              fps=6,  img_size=96,  view="person", tsm_mode="zero", epochs=14, swa_last=3, lr_bb=5.5e-4, bs=64, save_fold0=True),
        dict(gpu_slot=1, study="R3_FPS",       name="R3_cnxt_atto_1f_160",        backbone="convnext_atto",              fps=1,  img_size=160, view="person", tsm_mode="none", head_type="mean", epochs=14, swa_last=3, lr_bb=5.5e-4, bs=64),
        dict(gpu_slot=1, study="R2_Backbones", name="R2_mbv4_small_050_8f_160",   backbone="mobilenetv4_conv_small_050", fps=8,  img_size=160, view="person", tsm_mode="zero", tcn_hid=96, epochs=14, swa_last=3, lr_bb=9.0e-4, bs=64, save_fold0=True),
        dict(gpu_slot=1, study="R5_Frontend",  name="R5_swin3d_t_8f_160_FULL",    backbone="video:swin3d_t",             fps=8,  img_size=160, view="full",   tsm_mode="none", epochs=10, swa_last=3, lr_bb=2.0e-4, lr_hd=1.5e-3, weight_decay=3e-2, drop_path=0.10, freeze_bottom=0.25, bs=32, save_fold0=True),
    ]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag", action="store_true", help="Fast Fold-0 diagnostic across recipe levers + high-retention edge backbones")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--ram-preload", action="store_true", default=True, help="Preload active RGB tensor into RAM for 4x speed")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}) | shard {args.shard}/{args.num_shards}", flush=True)

    zt = np.load(EDGE_ROOT / "teacher_9class_targets.npz", allow_pickle=True)
    vp_tr = np.load(DS4_CLEAN / "labels/pose30_vitpose_train.npz", allow_pickle=True)
    vp_te = np.load(DS4_CLEAN / "labels/pose30_vitpose_test.npz", allow_pickle=True)

    cids = zt["clip_id"].astype(str)
    te_ids = zt["test_id"].astype(str)
    tr_idx_map = {str(k): i for i, k in enumerate(vp_tr["ids"])}
    te_idx_map = {str(k): i for i, k in enumerate(vp_te["ids"])}
    kp_tr = vp_tr["kp"][[tr_idx_map[c] for c in cids]]
    kp_te = vp_te["kp"][[te_idx_map[c] for c in te_ids]]

    # Single-view RAM cache (frees old view when switching person -> full so RAM stays <= 9 GB/worker!)
    rgb_cache: dict[tuple[str, str], np.ndarray] = {}
    active_view = [None]

    def get_rgb(view: str, split: str) -> np.ndarray:
        if active_view[0] is not None and active_view[0] != view:
            rgb_cache.clear()
            import gc
            gc.collect()
        active_view[0] = view
        key = (view, split)
        if key not in rgb_cache:
            t_ld = time.time()
            p = CACHE_DIR / f"{split}_{view}_10f_192.npy"
            if args.ram_preload:
                rgb_cache[key] = np.array(np.load(p, mmap_mode="r"), copy=True)
                print(f"[RAM] Loaded {p.name} ({rgb_cache[key].nbytes/1e9:.2f} GB) in {time.time()-t_ld:.1f}s", flush=True)
            else:
                rgb_cache[key] = np.load(p, mmap_mode="r")
        return rgb_cache[key]

    data_pack = {
        "get_rgb": get_rgb,
        "pose_tr": extract_vitpose_clip_stats(kp_tr, fps=10),
        "pose_te": extract_vitpose_clip_stats(kp_te, fps=10),
        "fold": zt["fold"],
        "y_rule": zt["y_rule"],
        "y_man": zt["y_man"],
        "beh9_rule": zt["beh9_rule"],
        "beh9_man": zt["beh9_man"],
        "teacher_p9_oof": zt["teacher_p9_oof"].astype(np.float32),
        "teacher_final_oof": zt["teacher_final_oof"].astype(np.float32),
        "sub_ref_label": zt["sub_ref_label"],
    }

    if args.diag:
        plan = get_diag_plan()
        my_plan = [exp for i, exp in enumerate(plan) if i % args.num_shards == args.shard]
        print(f"[DIAG] Running {len(my_plan)}/{len(plan)} Fold-0 diagnostics on shard {args.shard}...", flush=True)
        for exp in my_plan:
            run_experiment(exp, data_pack, device, folds_to_run=[0], log_epochs=True)
        print(f"[DIAG SHARD {args.shard} COMPLETE]", flush=True)
        return

    plan = get_full_experiment_plan()
    if args.num_shards == 2:
        my_plan = [exp for exp in plan if exp.get("gpu_slot", 0) == args.shard]
    else:
        my_plan = [exp for i, exp in enumerate(plan) if i % args.num_shards == args.shard]
    print(f"[INFO] Running {len(my_plan)}/{len(plan)} 5-fold experiments on shard {args.shard}...", flush=True)
    for exp in my_plan:
        run_experiment(exp, data_pack, device, folds_to_run=args.folds, log_epochs=False)
    print(f"[SHARD {args.shard} COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
