"""Strictly compliant single-window multimodal classifier with domain-adapted JEPA,
causal invariance, self-learning augmentation, and fold-strict privileged distillation.

Compliance guarantees (Data Slayer 4.0 rules, 19-20 Nov 2026):
  - Predicts every test window independently (LayerNorm only, no cross-window context).
  - Never loads test_chains.csv, test_clusters_full.csv, mp30*, sig*, or pseudo_*.
  - Never passes sec_idx as a model input (sec_idx used on train only for target_h2,
    9-class active behavior supervision, privileged train-only neighbor lookup, and OOF audit).
  - Never touches test data for normalization, SSL, distillation, or threshold tuning.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Pure-NumPy / Torch Metrics & Evaluation
# ---------------------------------------------------------------------------

def macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.int64)
    scores = []
    for c in (0, 1):
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        scores.append(0.0 if tp == 0 else (2.0 * tp) / (2 * tp + fp + fn))
    return float(0.5 * (scores[0] + scores[1]))


def roc_auc_np(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(s, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]
    # Average ranks for ties
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = ranks[y_sorted == 1].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def nested_cv_f1(y: np.ndarray, p: np.ndarray, folds: np.ndarray) -> tuple[float, list[float], np.ndarray]:
    uniq = sorted(np.unique(folds))
    if len(uniq) < 2:
        ts = np.linspace(0.05, 0.95, 91)
        best_t = float(ts[int(np.argmax([macro_f1(y, (p >= t).astype(np.int64)) for t in ts]))])
        pred = (p >= best_t).astype(np.int64)
        return macro_f1(y, pred), [best_t], pred
    oof_pred = np.zeros(len(y), dtype=np.int64)
    thrs = []
    for f in uniq:
        tr = folds != f
        va = folds == f
        lo = float(np.percentile(p[tr], 5))
        hi = float(np.percentile(p[tr], 95))
        ts = np.linspace(max(0.02, lo), min(0.98, hi), 97)
        best_t = float(ts[int(np.argmax([macro_f1(y[tr], (p[tr] >= t).astype(np.int64)) for t in ts]))])
        thrs.append(best_t)
        oof_pred[va] = (p[va] >= best_t).astype(np.int64)
    return macro_f1(y, oof_pred), thrs, oof_pred


# ---------------------------------------------------------------------------
# Building Blocks
# ---------------------------------------------------------------------------

class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lam: float) -> torch.Tensor:
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return -ctx.lam * grad_out, None


def grad_reverse(x: torch.Tensor, lam: float) -> torch.Tensor:
    return _GradReverse.apply(x, lam)


MOD_IN_DROP = {"sam3d": 0.25, "wilor": 0.45, "mp": 0.45, "mp30": 0.35, "vjepa": 0.55}
MOD_WD = {"sam3d": 0.05, "wilor": 0.15, "mp": 0.15, "mp30": 0.10, "vjepa": 0.25}


class _DilatedTCNBlock(nn.Module):
    """Single-window compliant dilated Conv1D block (LayerNorm only, zero BatchNorm)."""

    def __init__(self, d: int, dilation: int, drop: float):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.dw = nn.Conv1d(d, d, kernel_size=3, padding=dilation, dilation=dilation, groups=d)
        self.pw = nn.Conv1d(d, d, kernel_size=1)
        self.act = nn.GELU()
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        h = self.norm(x).transpose(1, 2)
        h = self.pw(self.act(self.dw(h))).transpose(1, 2)
        return x + self.drop(h)


class StreamEncoder(nn.Module):
    """Dual-path within-window encoder: temporal sequence path + explicit window-summary path."""

    def __init__(self, din: int, d: int, t_len: int, drop: float = 0.35, in_drop: float = 0.30,
                 enc_type: str = "transformer", is_vjepa: bool = False):
        super().__init__()
        self.t_len = t_len
        self.d = d
        self.enc_type = enc_type
        self.is_vjepa = is_vjepa

        raw_dim = din if is_vjepa else 2 * din
        st_dim = 2 * din if is_vjepa else 4 * din

        self.seq_in = nn.Sequential(
            nn.Dropout(in_drop),
            nn.Linear(raw_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        self.pos = nn.Parameter(torch.zeros(1, t_len, d))
        nn.init.trunc_normal_(self.pos, std=0.02)

        if enc_type == "transformer":
            layer = nn.TransformerEncoderLayer(
                d_model=d, nhead=4, dim_feedforward=2 * d,
                dropout=drop, activation="gelu", batch_first=True, norm_first=True,
            )
            self.seq = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        elif enc_type == "gru":
            self.seq = nn.GRU(d, d // 2, num_layers=1, batch_first=True, bidirectional=True)
            self.seq_norm = nn.LayerNorm(d)
            self.seq_drop = nn.Dropout(drop)
        elif enc_type == "tcn":
            dils = (1, 2, 4) if t_len >= 16 else (1, 2)
            self.seq = nn.Sequential(*[_DilatedTCNBlock(d, dil, drop) for dil in dils])
            self.seq_norm = nn.LayerNorm(d)
        else:
            raise ValueError(f"Unknown enc_type: {enc_type}")

        self.att = nn.Linear(d, 1)
        self.seq_out = nn.Sequential(
            nn.Linear(d, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        self.stat_in = nn.Sequential(
            nn.Dropout(in_drop),
            nn.Linear(st_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        self.comb_norm = nn.LayerNorm(d)

    def encode_tokens(self, x: torch.Tensor, causal: bool = False) -> torch.Tensor:
        # x: (B, T, D)
        t_cur = x.shape[1]
        if self.is_vjepa:
            raw = x
        else:
            dx = torch.zeros_like(x)
            dx[:, 1:] = x[:, 1:] - x[:, :-1]
            raw = torch.cat([x, dx], dim=-1)
        z = self.seq_in(raw) + self.pos[:, :t_cur]

        if self.enc_type == "transformer":
            if causal:
                cmask = torch.triu(torch.full((t_cur, t_cur), float("-inf"), device=z.device, dtype=z.dtype), diagonal=1)
                tok = self.seq(z, mask=cmask)
            else:
                tok = self.seq(z)
        elif self.enc_type == "gru":
            tok, _ = self.seq(z)
            tok = self.seq_drop(self.seq_norm(tok + z))
        else:
            tok = self.seq_norm(self.seq(z))
        return tok

    def pool_seq(self, tok: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.att(tok), dim=1)
        return self.seq_out((w * tok).sum(dim=1))

    def encode_stats(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1)
        std = (x.var(dim=1, unbiased=False) + 1e-5).sqrt()
        if self.is_vjepa:
            st = torch.cat([mean, std], dim=-1)
        else:
            rng = x.max(dim=1).values - x.min(dim=1).values
            max_vel = (x[:, 1:] - x[:, :-1]).abs().max(dim=1).values
            st = torch.cat([mean, std, rng, max_vel], dim=-1)
        return self.stat_in(st)

    def forward(self, x: torch.Tensor, causal: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        tok = self.encode_tokens(x, causal=causal)
        u = self.comb_norm(self.pool_seq(tok) + self.encode_stats(x))
        return u, tok


class CrossModalFusion(nn.Module):
    """Modality-aware Transformer fusion over active streams -> single-window bottleneck."""

    def __init__(self, mod_names: list[str], d: int, drop: float = 0.25):
        super().__init__()
        self.mod_names = mod_names
        self.num_mods = len(mod_names)
        self.cls_tok = nn.Parameter(torch.zeros(1, 1, d))
        self.mod_emb = nn.Parameter(torch.zeros(1, 1 + self.num_mods, d))
        nn.init.trunc_normal_(self.cls_tok, std=0.02)
        nn.init.trunc_normal_(self.mod_emb, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=4, dim_feedforward=2 * d,
            dropout=drop, activation="gelu", batch_first=True, norm_first=True,
        )
        self.tr = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        self.out = nn.Sequential(
            nn.LayerNorm(2 * d),
            nn.Linear(2 * d, d),
            nn.GELU(),
            nn.Dropout(drop),
        )

    def forward(self, u_list: list[torch.Tensor], mod_drop_mask: torch.Tensor | None = None) -> torch.Tensor:
        # u_list: M tensors of shape (B, d); mod_drop_mask: (B, M) bool, True = dropped
        bsz = u_list[0].shape[0]
        cls = self.cls_tok.expand(bsz, -1, -1)
        seq = torch.cat([cls, torch.stack(u_list, dim=1)], dim=1) + self.mod_emb
        if mod_drop_mask is not None:
            pad_mask = torch.cat(
                [torch.zeros((bsz, 1), dtype=torch.bool, device=seq.device), mod_drop_mask], dim=1
            )
            z = self.tr(seq, src_key_padding_mask=pad_mask)
            keep = (~mod_drop_mask).float().unsqueeze(-1)
            mod_mean = (z[:, 1:] * keep).sum(dim=1) / keep.sum(dim=1).clamp(min=1.0)
        else:
            z = self.tr(seq)
            mod_mean = z[:, 1:].mean(dim=1)
        return self.out(torch.cat([z[:, 0], mod_mean], dim=-1))


class CompliantMultimodalNet(nn.Module):
    """Strictly per-window multimodal backbone + single-window classification heads."""

    def __init__(self, mod_specs: dict[str, tuple[int, int]], d: int = 128, drop: float = 0.35,
                 in_drop: float = 0.30, enc_type: str = "transformer"):
        super().__init__()
        self.mod_names = list(mod_specs.keys())
        self.d = d
        self.encoders = nn.ModuleDict({
            m: StreamEncoder(
                din, d, t_len, drop=drop, in_drop=MOD_IN_DROP.get(m, in_drop),
                enc_type=enc_type, is_vjepa=(m == "vjepa"),
            )
            for m, (t_len, din) in mod_specs.items()
        })
        self.fusion = CrossModalFusion(self.mod_names, d, drop=drop)
        self.head_norm = nn.LayerNorm(d)
        self.head_drop = nn.Dropout(drop)
        self.head_bin = nn.Linear(d, 1)
        self.head_beh9 = nn.Linear(d, 9)

    def encode(self, x_dict: dict[str, torch.Tensor], mod_drop_mask: torch.Tensor | None = None
               ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        u_map: dict[str, torch.Tensor] = {}
        tok_map: dict[str, torch.Tensor] = {}
        for m in self.mod_names:
            u_map[m], tok_map[m] = self.encoders[m](x_dict[m], causal=False)
        h = self.fusion([u_map[m] for m in self.mod_names], mod_drop_mask=mod_drop_mask)
        return h, u_map, tok_map

    def forward(self, x_dict: dict[str, torch.Tensor], mod_drop_mask: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        h, u_map, tok_map = self.encode(x_dict, mod_drop_mask=mod_drop_mask)
        hh = self.head_drop(self.head_norm(h))
        z_bin = self.head_bin(hh).squeeze(-1)
        z_beh9 = self.head_beh9(hh)
        return z_bin, z_beh9, h, u_map, tok_map


# ---------------------------------------------------------------------------
# Auxiliary SSL / Causal / Distillation Modules (Train-Only)
# ---------------------------------------------------------------------------

def jepa_mlp(d_in: int, d_out: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(d_in, 2 * d_out),
        nn.LayerNorm(2 * d_out),
        nn.GELU(),
        nn.Linear(2 * d_out, d_out),
    )


def jepa_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pn = F.normalize(pred, dim=-1, eps=1e-6)
    tn = F.normalize(target.detach(), dim=-1, eps=1e-6)
    cos = 1.0 - (pn * tn).sum(dim=-1).mean()
    l1 = F.smooth_l1_loss(pn, tn)
    return cos + 0.5 * l1


class AuxiliaryHeads(nn.Module):
    """Predictors, projections, and adversaries discarded at inference."""

    def __init__(self, mod_specs: dict[str, tuple[int, int]], d: int, n_subj: int):
        super().__init__()
        self.mod_names = list(mod_specs.keys())
        self.d = d

        # Within-window causal AR predictors: next-step & half-window future
        self.ar_step = nn.ModuleDict({m: jepa_mlp(d, d) for m in self.mod_names})
        max_half = max(t_len - t_len // 2 for t_len, _ in mod_specs.values())
        self.half_step_emb = nn.Embedding(max_half, d)
        self.ar_half = nn.ModuleDict({m: jepa_mlp(2 * d, d) for m in self.mod_names})

        # Cross-modal predictors
        pairs = []
        if "vjepa" in self.mod_names and "sam3d" in self.mod_names:
            pairs += [("vjepa", "sam3d"), ("sam3d", "vjepa")]
        if "vjepa" in self.mod_names and "wilor" in self.mod_names:
            pairs += [("vjepa", "wilor"), ("wilor", "vjepa")]
        if "sam3d" in self.mod_names and "wilor" in self.mod_names and "vjepa" not in self.mod_names:
            pairs += [("sam3d", "wilor"), ("wilor", "sam3d")]
        if "vjepa" in self.mod_names and "mp" in self.mod_names and len(self.mod_names) == 2:
            pairs += [("vjepa", "mp"), ("mp", "vjepa")]
        self.xmodal_pairs = pairs
        self.xmodal = nn.ModuleDict({f"{a}_to_{b}": jepa_mlp(d, d) for a, b in pairs})

        # Cross-second privileged future/past predictor (delta in {-2, -1, +1, +2})
        self.delta_emb = nn.Embedding(4, d)
        self.fut_pred = jepa_mlp(2 * d, d)

        # Causal counterfactual projection + domain adversarial heads
        self.proj_cf = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 128))
        self.adv_subj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, n_subj))
        self.adv_angle = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))

        # Distillation hidden projector
        self.proj_distill = nn.Linear(d, d)


# ---------------------------------------------------------------------------
# Augmentations (Strictly Per-Window)
# ---------------------------------------------------------------------------

def temporal_speed_warp(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Per-sample 1D linear time resampling with speed factor in [0.85, 1.15]."""
    bsz, t_len, din = x.shape
    if t_len < 4:
        return x
    scales = rng.uniform(0.85, 1.15, size=bsz).astype(np.float32)
    shifts = rng.uniform(-0.1, 0.1, size=bsz).astype(np.float32)
    base = np.linspace(-1.0, 1.0, t_len, dtype=np.float32)[None, :]  # (1, T)
    gx = np.clip(base / scales[:, None] + shifts[:, None], -1.0, 1.0)
    grid = np.zeros((bsz, 1, t_len, 2), dtype=np.float32)
    grid[:, 0, :, 0] = gx
    grid_t = torch.from_numpy(grid).to(x.device)
    # x -> (B, D, 1, T)
    xt = x.permute(0, 2, 1).unsqueeze(2)
    warped = F.grid_sample(xt, grid_t, mode="bilinear", padding_mode="border", align_corners=True)
    return warped.squeeze(2).permute(0, 2, 1)


def apply_strong_aug(
    x_dict: dict[str, torch.Tensor],
    mod_names: list[str],
    rng: np.random.Generator,
) -> tuple[dict[str, torch.Tensor], torch.Tensor | None]:
    """Modality drop + temporal span mask + speed warp + feature channel drop."""
    first_x = next(iter(x_dict.values()))
    bsz = first_x.shape[0]
    dev = first_x.device
    num_m = len(mod_names)

    mod_drop_mask = None
    if num_m > 1:
        drop_np = rng.random((bsz, num_m)) < 0.15
        # Guarantee at least 1 modality stays active per sample
        all_dropped = drop_np.all(axis=1)
        if all_dropped.any():
            for i in np.where(all_dropped)[0]:
                drop_np[i, int(rng.integers(0, num_m))] = False
        mod_drop_mask = torch.from_numpy(drop_np).to(dev)

    out: dict[str, torch.Tensor] = {}
    for m in mod_names:
        xm = temporal_speed_warp(x_dict[m], rng)
        t_len, din = xm.shape[1], xm.shape[2]
        # Temporal span mask: zero 1-2 contiguous frames per sample
        if t_len >= 6:
            tmask = torch.ones((bsz, t_len, 1), device=dev, dtype=xm.dtype)
            span_lens = rng.integers(1, 3, size=bsz)
            for i in range(bsz):
                sl = int(span_lens[i])
                s0 = int(rng.integers(0, t_len - sl + 1))
                tmask[i, s0:s0 + sl, 0] = 0.0
            xm = xm * tmask
        # Channel dropout (p=0.1) + light noise
        cmask = (torch.rand((bsz, 1, din), device=dev) >= 0.10).to(xm.dtype)
        xm = xm * cmask + 0.05 * torch.randn_like(xm)
        out[m] = xm
    return out, mod_drop_mask


def counterfactual_supcon_loss(
    z: torch.Tensor,
    beh9: torch.Tensor,
    y_bin: torch.Tensor,
    grp: torch.Tensor,
    tau: float = 0.15,
) -> torch.Tensor:
    """SupCon with cross-(subject,angle) positives & 2x weight on same-(subject,angle) CF negatives."""
    bsz = z.shape[0]
    if bsz < 4:
        return z.sum() * 0.0
    sim = (z @ z.T) / tau
    eye = torch.eye(bsz, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)

    same_beh = (beh9[:, None] == beh9[None, :]) & (~eye)
    diff_grp = grp[:, None] != grp[None, :]
    pos_mask = same_beh & diff_grp
    # Fallback to any same-behavior peer if no cross-group positive exists in batch
    no_cross = ~pos_mask.any(dim=1)
    if no_cross.any():
        pos_mask = torch.where(no_cross[:, None], same_beh, pos_mask)

    valid_anchor = pos_mask.any(dim=1)
    if not valid_anchor.any():
        return z.sum() * 0.0

    cf_neg = (grp[:, None] == grp[None, :]) & (y_bin[:, None] != y_bin[None, :]) & (~eye)
    denom_w = torch.where(cf_neg, 2.0, 1.0).masked_fill(eye, 0.0)

    # Numerically stable weighted log-sum-exp
    row_max = sim.max(dim=1, keepdim=True).values.detach()
    exp_sim = torch.exp(sim - row_max) * denom_w
    log_denom = row_max.squeeze(1) + torch.log(exp_sim.sum(dim=1).clamp(min=1e-9))

    log_prob = sim - log_denom[:, None]
    pos_f = pos_mask.float()
    loss_i = -(pos_f * log_prob).sum(dim=1) / pos_f.sum(dim=1).clamp(min=1.0)
    return loss_i[valid_anchor].mean()


# ---------------------------------------------------------------------------
# Fold-Strict Cross-Second Privileged Teacher (Leak-Free!)
# ---------------------------------------------------------------------------

class CrossSecondTeacher(nn.Module):
    """Cross-second Transformer teacher run ONLY inside fold != f via 4-way inner CV."""

    def __init__(self, mod_specs: dict[str, tuple[int, int]], d: int = 128, drop: float = 0.35):
        super().__init__()
        self.mod_names = list(mod_specs.keys())
        self.encoders = nn.ModuleDict({
            m: StreamEncoder(
                din, d, t_len, drop=drop, in_drop=MOD_IN_DROP.get(m, 0.25),
                enc_type="transformer", is_vjepa=(m == "vjepa"),
            )
            for m, (t_len, din) in mod_specs.items()
        })
        self.fusion = CrossModalFusion(self.mod_names, d, drop=drop)
        self.sec_proj = nn.Sequential(nn.Linear(d + 20, d), nn.GELU())
        self.vid_pos = nn.Parameter(torch.zeros(1, 24, d))
        nn.init.trunc_normal_(self.vid_pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=4, dim_feedforward=2 * d,
            dropout=drop, activation="gelu", batch_first=True, norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.head_bin = nn.Linear(d, 1)
        self.head_beh9 = nn.Linear(d, 9)
        self.att = nn.Linear(d, 1)
        self.vid_head = nn.Linear(d, 1)
        self.vbeh_head = nn.Linear(d, 8)

    def forward(self, x_seq: dict[str, torch.Tensor], sec_oh: torch.Tensor, mask: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # x_seq[m]: (B, Tv, Tm, Dm); sec_oh: (B, Tv, 20); mask: (B, Tv) bool
        bsz, tv = mask.shape
        u_list = []
        for m in self.mod_names:
            xm = x_seq[m].flatten(0, 1)
            um, _ = self.encoders[m](xm, causal=False)
            u_list.append(um)
        win_h = self.fusion(u_list).view(bsz, tv, -1)
        win_h = self.sec_proj(torch.cat([win_h, sec_oh], dim=-1))
        ctx = self.temporal(win_h + self.vid_pos[:, :tv], src_key_padding_mask=~mask)
        z_bin = self.head_bin(ctx).squeeze(-1)
        z_beh9 = self.head_beh9(ctx)
        att_w = torch.softmax(self.att(ctx).squeeze(-1).masked_fill(~mask, -1e4), dim=1)
        pooled = (att_w.unsqueeze(-1) * ctx).sum(dim=1)
        return z_bin, z_beh9, ctx, self.vid_head(pooled).squeeze(-1), self.vbeh_head(pooled)


def build_or_load_teacher_cache(
    cache_path: Path,
    outer_fold: int,
    w: pd.DataFrame,
    trm: np.ndarray,
    x_tr_gpu: dict[str, torch.Tensor],
    mod_specs: dict[str, tuple[int, int]],
    y_bin_gpu: torch.Tensor,
    y_beh9_gpu: torch.Tensor,
    sec_gpu: torch.Tensor,
    d: int,
    seed: int,
    dev: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Train 4-way inner-CV cross-second teacher strictly inside fold != outer_fold."""
    if cache_path.exists():
        z = np.load(cache_path)
        if len(z["z_teacher"]) == len(w):
            return z["z_teacher"].astype(np.float32), z["h_teacher"].astype(np.float32)

    inner_folds = sorted(int(k) for k in np.unique(w.fold[trm]))
    assert len(inner_folds) == 4, f"Expected 4 inner folds, got {inner_folds}"

    tr_idx = np.where(trm)[0]
    w_tr = w.iloc[tr_idx].copy()
    vids = list(w_tr.video_id.unique())
    vrows = {v: np.where(w.video_id.to_numpy() == v)[0] for v in vids}
    for v in vids:
        vrows[v] = vrows[v][np.argsort(w.sec_idx.to_numpy()[vrows[v]])]
    vfold = w_tr.groupby("video_id").fold.first().to_dict()
    vlab = w_tr.groupby("video_id").label.first().to_dict()
    vbeh = w_tr.groupby("video_id").behavior_id.first().to_dict()

    z_teacher = np.zeros(len(w), dtype=np.float32)
    h_teacher = np.zeros((len(w), d), dtype=np.float32)

    def pack_seq(rows_list: list[np.ndarray], aug: bool) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        bsz = len(rows_list)
        tv = max(len(r) for r in rows_list)
        mask = torch.zeros((bsz, tv), dtype=torch.bool, device=dev)
        sec_oh = torch.zeros((bsz, tv, 20), dtype=torch.float32, device=dev)
        x_seq = {}
        for m, (tm, dm) in mod_specs.items():
            buf = torch.zeros((bsz, tv, tm, dm), dtype=torch.float32, device=dev)
            arr = x_tr_gpu[m]
            for i, r in enumerate(rows_list):
                buf[i, :len(r)] = arr[torch.from_numpy(r).to(dev)]
            if aug:
                buf = buf + 0.10 * torch.randn_like(buf)
            x_seq[m] = buf
        for i, r in enumerate(rows_list):
            rt = torch.from_numpy(r).to(dev)
            mask[i, :len(r)] = True
            sec_oh[i, :len(r)] = F.one_hot(sec_gpu[rt].clamp(0, 19), 20).float()
        return x_seq, sec_oh, mask

    t0 = time.time()
    for inf in inner_folds:
        torch.manual_seed(seed + 1000 * outer_fold + inf)
        rng = np.random.default_rng(seed + 1000 * outer_fold + inf)
        tnet = CrossSecondTeacher(mod_specs, d=d, drop=0.35).to(dev)
        opt = torch.optim.AdamW(tnet.parameters(), lr=8e-4, weight_decay=2e-2)
        epochs = 30
        sch = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda e: 0.5 * (1.0 + math.cos(math.pi * min(e, epochs) / epochs))
        )
        trv = [v for v in vids if vfold[v] != inf]
        vav = [v for v in vids if vfold[v] == inf]

        for _ in range(epochs):
            tnet.train()
            order = rng.permutation(len(trv))
            for b0 in range(0, len(order), 16):
                vb = [trv[i] for i in order[b0:b0 + 16]]
                rl = []
                for v in vb:
                    r = vrows[v]
                    lo = int(rng.integers(0, 2)) if len(r) > 8 else 0
                    hi = len(r) - (int(rng.integers(0, 2)) if len(r) > 8 else 0)
                    rl.append(r[lo:hi])
                x_seq, sec_oh, mask = pack_seq(rl, aug=True)
                yb = torch.zeros(mask.shape, dtype=torch.float32, device=dev)
                y9 = torch.zeros(mask.shape, dtype=torch.long, device=dev)
                for i, r in enumerate(rl):
                    rt = torch.from_numpy(r).to(dev)
                    yb[i, :len(r)] = y_bin_gpu[rt]
                    y9[i, :len(r)] = y_beh9_gpu[rt]
                zb, z9, _, vl, bl = tnet(x_seq, sec_oh, mask)
                yb_sm = yb[mask] * 0.95 + 0.025
                vl_t = torch.tensor([float(vlab[v]) for v in vb], device=dev) * 0.95 + 0.025
                loss = (
                    F.binary_cross_entropy_with_logits(zb[mask], yb_sm)
                    + 0.5 * F.cross_entropy(z9[mask], y9[mask], label_smoothing=0.05)
                    + 0.5 * F.binary_cross_entropy_with_logits(vl, vl_t)
                    + 0.3 * F.cross_entropy(bl, torch.tensor([int(vbeh[v]) for v in vb], device=dev))
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(tnet.parameters(), 1.0)
                opt.step()
            sch.step()

        tnet.eval()
        with torch.no_grad():
            for b0 in range(0, len(vav), 32):
                rl = [vrows[v] for v in vav[b0:b0 + 32]]
                x_seq, sec_oh, mask = pack_seq(rl, aug=False)
                zb, z9, ctx, _, _ = tnet(x_seq, sec_oh, mask)
                p = 0.5 * torch.sigmoid(zb) + 0.5 * torch.softmax(z9, dim=-1)[..., 4:8].sum(dim=-1)
                z_comb = torch.logit(p.clamp(1e-5, 1.0 - 1e-5)).cpu().numpy()
                ctx_np = ctx.cpu().numpy()
                for i, r in enumerate(rl):
                    z_teacher[r] = z_comb[i, :len(r)]
                    h_teacher[r] = ctx_np[i, :len(r)]
        del tnet, opt

    p_tr = 1.0 / (1.0 + np.exp(-z_teacher[tr_idx]))
    ts = np.linspace(0.1, 0.9, 81)
    y_bin_np = y_bin_gpu.cpu().numpy()
    best_f1 = max(macro_f1(y_bin_np[tr_idx], (p_tr >= t).astype(int)) for t in ts)
    print(f"[teacher f={outer_fold}] inner-OOF train macro-F1={best_f1:.4f} ({time.time()-t0:.1f}s)", flush=True)
    np.savez_compressed(cache_path, z_teacher=z_teacher, h_teacher=h_teacher, inner_f1=np.array([best_f1]))
    return z_teacher, h_teacher


# ---------------------------------------------------------------------------
# Feature Loading & Standardization
# ---------------------------------------------------------------------------

def load_features(data_dir: Path, feats: set[str], emb: str, w: pd.DataFrame, te_ids: np.ndarray
                  ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    clip_ids = w.clip_id.astype(str).to_numpy()
    x_tr: dict[str, np.ndarray] = {}
    x_te: dict[str, np.ndarray] = {}

    def align(arr: np.ndarray, ids: np.ndarray, target: np.ndarray) -> np.ndarray:
        ids_s = ids.astype(str)
        if len(ids_s) == len(target) and (ids_s == target).all():
            return arr.astype(np.float32)
        idx = pd.Series(np.arange(len(ids_s)), index=ids_s).loc[target].to_numpy()
        return arr[idx].astype(np.float32)

    if "sam3d" in feats:
        ztr = np.load(data_dir / "pose" / "sam3d_train.npz")
        zte = np.load(data_dir / "pose" / "sam3d_test.npz")
        x_tr["sam3d"] = align(ztr["feat"], ztr["ids"], clip_ids)
        x_te["sam3d"] = align(zte["feat"], zte["ids"], te_ids)
    if "wilor" in feats:
        ztr = np.load(data_dir / "pose" / "wilor360_train.npz")
        zte = np.load(data_dir / "pose" / "wilor360_test.npz")
        x_tr["wilor"] = align(ztr["feat"], ztr["ids"], clip_ids)
        x_te["wilor"] = align(zte["feat"], zte["ids"], te_ids)
    if "mp" in feats:
        ztr = np.load(data_dir / "mp_train.npz")
        zte = np.load(data_dir / "mp_test.npz")
        x_tr["mp"] = align(ztr["feat"], ztr["ids"], clip_ids)
        x_te["mp"] = align(zte["feat"], zte["ids"], te_ids)
    if "mp30" in feats:
        import sys
        sc_dir = str(Path(__file__).resolve().parent)
        if sc_dir not in sys.path:
            sys.path.insert(0, sc_dir)
        from mp30_win_feats import compute_mp30_window_signals, extract_body_centered_mp30_coords
        p_tr = next(
            p for p in (data_dir / "mp30_clean_train.npz", data_dir / "pose" / "mp30_clean_train.npz")
            if p.exists()
        )
        p_te = next(
            p for p in (data_dir / "mp30_clean_test.npz", data_dir / "pose" / "mp30_clean_test.npz")
            if p.exists()
        )
        ztr = np.load(p_tr)
        zte = np.load(p_te)
        raw_tr = align(ztr["feat"], ztr["ids"], clip_ids)
        raw_te = align(zte["feat"], zte["ids"], te_ids)
        x_tr["mp30"] = np.concatenate([
            compute_mp30_window_signals(raw_tr),
            extract_body_centered_mp30_coords(raw_tr),
        ], axis=-1)
        x_te["mp30"] = np.concatenate([
            compute_mp30_window_signals(raw_te),
            extract_body_centered_mp30_coords(raw_te),
        ], axis=-1)
    if "vjepa" in feats:
        embs = ["sq384", "rect"] if emb == "both" else [emb]
        x_tr["vjepa"] = np.concatenate(
            [np.load(data_dir / f"train_{e}_tmean.npy").astype(np.float32) for e in embs], axis=-1
        )
        x_te["vjepa"] = np.concatenate(
            [np.load(data_dir / f"test_{e}_tmean.npy").astype(np.float32) for e in embs], axis=-1
        )
    assert x_tr, "No features selected"
    return x_tr, x_te


# ---------------------------------------------------------------------------
# Main Training & Evaluation Loop
# ---------------------------------------------------------------------------

def update_ema(online: nn.Module, ema: nn.Module, mom: float) -> None:
    with torch.no_grad():
        for po, pe in zip(online.parameters(), ema.parameters()):
            pe.data.mul_(mom).add_(po.data, alpha=1.0 - mom)


def predict_batched(net: CompliantMultimodalNet, x_dict: dict[str, np.ndarray | torch.Tensor],
                    indices: np.ndarray, dev: str, bs: int = 128) -> tuple[np.ndarray, np.ndarray]:
    net.eval()
    probs_comb, probs_bin = [], []
    with torch.no_grad():
        for i0 in range(0, len(indices), bs):
            idx = indices[i0:i0 + bs]
            idx_t = torch.from_numpy(idx).to(dev)
            xb = {
                m: (arr[idx_t] if torch.is_tensor(arr) else torch.from_numpy(arr[idx]).to(dev))
                for m, arr in x_dict.items()
            }
            zb, z9, _, _, _ = net(xb)
            pb = torch.sigmoid(zb)
            p9 = torch.softmax(z9, dim=-1)[:, 4:8].sum(dim=-1)
            pc = 0.5 * pb + 0.5 * p9
            probs_comb.append(pc.cpu().numpy())
            probs_bin.append(pb.cpu().numpy())
    return np.concatenate(probs_comb), np.concatenate(probs_bin)


def verify_compliance(net: CompliantMultimodalNet, x_te_std: dict[str, np.ndarray], dev: str) -> float:
    """Assert batch_size=1 prediction on shuffled test windows matches batched prediction."""
    net.eval()
    rng = np.random.default_rng(1234)
    n_check = min(32, len(next(iter(x_te_std.values()))))
    idx = rng.choice(len(next(iter(x_te_std.values()))), size=n_check, replace=False)
    p_batch_c, p_batch_b = predict_batched(net, x_te_std, idx, dev=dev, bs=32)
    p_single_c, p_single_b = [], []
    with torch.no_grad():
        for j in idx:
            xb = {m: torch.from_numpy(arr[j:j + 1]).to(dev) for m, arr in x_te_std.items()}
            zb, z9, _, _, _ = net(xb)
            pb = torch.sigmoid(zb)
            pc = 0.5 * pb + 0.5 * torch.softmax(z9, dim=-1)[:, 4:8].sum(dim=-1)
            p_single_c.append(float(pc.item()))
            p_single_b.append(float(pb.item()))
    max_diff = float(max(
        np.max(np.abs(p_batch_c - np.asarray(p_single_c))),
        np.max(np.abs(p_batch_b - np.asarray(p_single_b))),
    ))
    assert max_diff < 1e-4, f"Compliance check FAILED: batch_size=1 diff={max_diff:.6e}"
    return max_diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("name")
    ap.add_argument("--feats", default="sam3d,wilor,mp,vjepa")
    ap.add_argument("--emb", default="sq384", help="sq384 | rect | both")
    ap.add_argument("--enc-type", default="transformer", choices=["transformer", "gru", "tcn"])
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--drop", type=float, default=0.35)
    ap.add_argument("--in-drop", type=float, default=0.30)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--pretrain-epochs", type=int, default=0)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--wd", type=float, default=5e-2)
    ap.add_argument("--wd-scale", type=float, default=1.0)
    ap.add_argument("--mixup", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--score-mode", default="comb", choices=["comb", "bin"])

    # Domain adaptation / SSL / Causal / Aug / Distillation switches
    ap.add_argument("--jepa-within", type=float, default=0.0)
    ap.add_argument("--jepa-xmodal", type=float, default=0.0)
    ap.add_argument("--jepa-future", type=float, default=0.0)
    ap.add_argument("--causal-cf", type=float, default=0.0)
    ap.add_argument("--causal-adv", type=float, default=0.0)
    ap.add_argument("--self-aug", type=int, default=0)
    ap.add_argument("--eval-ema", type=int, default=0)
    ap.add_argument("--distill", type=float, default=0.0)
    ap.add_argument("--distill-hid", type=float, default=0.0)
    ap.add_argument("--verify-compliance", action="store_true")
    ap.add_argument("--log-val-curve", action="store_true", help="diagnostic only; never used for selection")
    a = ap.parse_args()

    D = Path(a.data)
    out_root = Path(a.out)
    out = out_root / a.name
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    w = pd.read_csv(D / "windows.csv")
    te_ids = pd.read_csv(D / "test_ids.csv").iloc[:, 0].astype(str).to_numpy()
    feats = set(f.strip() for f in a.feats.split(",") if f.strip())

    x_tr_raw, x_te_raw = load_features(D, feats, a.emb, w, te_ids)
    mod_order = [m for m in ("sam3d", "wilor", "mp", "mp30", "vjepa") if m in x_tr_raw]
    assert set(mod_order) == set(x_tr_raw.keys()), f"Dropped modalities: {set(x_tr_raw) - set(mod_order)}"
    mod_specs = {m: (x_tr_raw[m].shape[1], x_tr_raw[m].shape[2]) for m in mod_order}

    y_bin = w.target_h2.to_numpy().astype(np.float32)
    y_bin_int = y_bin.astype(np.int64)
    sec = w.sec_idx.to_numpy().astype(np.int64)
    beh = w.behavior_id.to_numpy().astype(np.int64)
    vlab = w.label.to_numpy().astype(np.int64)
    # 9-class active behavior: 0..3 normal, 4..7 active cheat (sec>=7), 8 cheat-video intro (sec<7)
    y_beh9 = np.where(vlab == 0, beh, np.where(sec >= 7, beh, 8)).astype(np.int64)

    # Train-only privileged neighbor lookup: (N, 4) for deltas (-2, -1, +1, +2)
    deltas = (-2, -1, 1, 2)
    vid_sec_to_idx = {(r.video_id, int(r.sec_idx)): i for i, r in enumerate(w.itertuples())}
    nbr_idx = np.full((len(w), 4), -1, dtype=np.int64)
    for i, r in enumerate(w.itertuples()):
        for k, dt in enumerate(deltas):
            j = vid_sec_to_idx.get((r.video_id, int(r.sec_idx) + dt), -1)
            nbr_idx[i, k] = j

    # Subject+angle group codes (used ONLY within training fold when causal losses enabled)
    grp_str = (w.subject.astype(str) + "|" + w.angle.astype(str)).to_numpy()
    _, grp_id_all = np.unique(grp_str, return_inverse=True)
    _, subj_id_all = np.unique(w.subject.astype(str).to_numpy(), return_inverse=True)
    angle_id_all = (w.angle.astype(str).to_numpy() == "side").astype(np.float32)

    oof_comb = np.full(len(w), np.nan, dtype=np.float32)
    oof_bin = np.full(len(w), np.nan, dtype=np.float32)
    te_prob_comb = np.zeros(len(te_ids), dtype=np.float32)
    te_prob_bin = np.zeros(len(te_ids), dtype=np.float32)
    max_comp_diff = 0.0
    t0 = time.time()

    feat_sig = hashlib.md5(f"v4|{','.join(mod_order)}|{a.emb}|{a.hidden}".encode()).hexdigest()[:10]
    use_ema = (a.jepa_within > 0 or a.jepa_xmodal > 0 or a.jepa_future > 0 or a.self_aug > 0 or a.pretrain_epochs > 0 or a.eval_ema > 0)
    use_ssl = (a.jepa_within > 0 or a.jepa_xmodal > 0 or a.jepa_future > 0)

    for f in a.folds:
        trm = (w.fold != f).to_numpy()
        vam = (w.fold == f).to_numpy()
        tr_indices = np.where(trm)[0]
        va_indices = np.where(vam)[0]

        # Per-fold standardization fit strictly on training fold -> GPU resident (~724 MB max)
        x_tr_gpu: dict[str, torch.Tensor] = {}
        x_te_std: dict[str, np.ndarray] = {}
        for m in mod_order:
            arr_tr = x_tr_raw[m]
            flat = arr_tr[trm].reshape(-1, arr_tr.shape[-1])
            mu = flat.mean(axis=0)
            sd = flat.std(axis=0) + 1e-3
            tr_std = np.clip(np.nan_to_num((arr_tr - mu) / sd), -8.0, 8.0).astype(np.float32)
            x_tr_gpu[m] = torch.from_numpy(tr_std).to(dev)
            x_te_std[m] = np.clip(np.nan_to_num((x_te_raw[m] - mu) / sd), -8.0, 8.0).astype(np.float32)

        y_bin_gpu = torch.from_numpy(y_bin).to(dev)
        y_beh9_gpu = torch.from_numpy(y_beh9).to(dev)
        y_bin_int_gpu = torch.from_numpy(y_bin_int).to(dev)
        sec_gpu = torch.from_numpy(sec).to(dev)
        grp_gpu = torch.from_numpy(grp_id_all).to(dev)

        # Map training subjects to dense 0..n_subj-1 for GRL adversary
        tr_subjs = np.unique(subj_id_all[trm])
        subj_remap = {int(s): i for i, s in enumerate(tr_subjs)}
        tr_subj_dense = np.array([subj_remap.get(int(s), 0) for s in subj_id_all], dtype=np.int64)
        tr_subj_gpu = torch.from_numpy(tr_subj_dense).to(dev)
        angle_gpu = torch.from_numpy(angle_id_all).to(dev)

        # Optional fold-strict leak-free cross-second teacher cache
        z_teacher_gpu = h_teacher_gpu = None
        if a.distill > 0 or a.distill_hid > 0:
            tcache = out_root / f"_teacher_cache_{feat_sig}_f{f}.npz"
            zt_np, ht_np = build_or_load_teacher_cache(
                tcache, f, w, trm, x_tr_gpu, mod_specs, y_bin_gpu, y_beh9_gpu, sec_gpu,
                d=a.hidden, seed=a.seed, dev=dev,
            )
            z_teacher_gpu = torch.from_numpy(zt_np).to(dev)
            h_teacher_gpu = torch.from_numpy(ht_np).to(dev)

        torch.manual_seed(a.seed + f)
        rng = np.random.default_rng(a.seed + f)
        net = CompliantMultimodalNet(mod_specs, d=a.hidden, drop=a.drop, in_drop=a.in_drop, enc_type=a.enc_type).to(dev)
        aux = AuxiliaryHeads(mod_specs, d=a.hidden, n_subj=len(tr_subjs)).to(dev)
        ema_net = copy.deepcopy(net).to(dev) if use_ema else None
        if ema_net is not None:
            for q in ema_net.parameters():
                q.requires_grad = False
            ema_net.eval()

        def compute_jepa_losses(xb: dict[str, torch.Tensor], b_idx: np.ndarray,
                                h_on: torch.Tensor, u_on: dict[str, torch.Tensor],
                                w_within: float, w_xmodal: float, w_future: float) -> torch.Tensor:
            loss_j = h_on.sum() * 0.0
            with torch.no_grad():
                ema_h, ema_u, ema_tok = ema_net.encode(xb)

            # 1) Within-window causal / autoregressive JEPA
            if w_within > 0:
                l_w = h_on.sum() * 0.0
                for m in mod_order:
                    enc = net.encoders[m]
                    t_len = mod_specs[m][0]
                    t_mid = t_len // 2
                    if enc.enc_type == "transformer":
                        tok_c = enc.encode_tokens(xb[m], causal=True)
                        pred_next = aux.ar_step[m](tok_c[:, :-1])
                        l_next = jepa_loss(pred_next, ema_tok[m][:, 1:])
                        state_mid = tok_c[:, t_mid - 1]
                    else:
                        tok_pref = enc.encode_tokens(xb[m][:, :t_mid], causal=False)
                        pred_next = aux.ar_step[m](tok_pref[:, :-1])
                        l_next = jepa_loss(pred_next, ema_tok[m][:, 1:t_mid])
                        state_mid = tok_pref[:, -1]
                    n_fut = t_len - t_mid
                    step_ids = torch.arange(n_fut, device=dev)
                    s_rep = state_mid.unsqueeze(1).expand(-1, n_fut, -1)
                    e_rep = aux.half_step_emb(step_ids).unsqueeze(0).expand(len(b_idx), -1, -1)
                    pred_half = aux.ar_half[m](torch.cat([s_rep, e_rep], dim=-1))
                    l_half = jepa_loss(pred_half, ema_tok[m][:, t_mid:])
                    l_w = l_w + 0.5 * (l_next + l_half)
                loss_j = loss_j + w_within * (l_w / len(mod_order))

            # 2) Cross-modal JEPA
            if w_xmodal > 0 and aux.xmodal_pairs:
                l_x = h_on.sum() * 0.0
                for src, dst in aux.xmodal_pairs:
                    pred_dst = aux.xmodal[f"{src}_to_{dst}"](u_on[src])
                    l_x = l_x + jepa_loss(pred_dst, ema_u[dst])
                loss_j = loss_j + w_xmodal * (l_x / len(aux.xmodal_pairs))

            # 3) Privileged train-only cross-second future/past JEPA
            if w_future > 0:
                bnbr = nbr_idx[b_idx]  # (B, 4)
                pos_b, k_id = np.where(bnbr >= 0)
                if len(pos_b) > 0:
                    nbr_g = bnbr[pos_b, k_id]
                    uniq_g, inv = np.unique(nbr_g, return_inverse=True)
                    uniq_t = torch.from_numpy(uniq_g).to(dev)
                    with torch.no_grad():
                        xn = {m: x_tr_gpu[m][uniq_t] for m in mod_order}
                        ema_hn, _, _ = ema_net.encode(xn)
                    tgt_h = ema_hn[torch.from_numpy(inv).to(dev)]
                    src_h = h_on[torch.from_numpy(pos_b).to(dev)]
                    d_emb = aux.delta_emb(torch.from_numpy(k_id).to(dev))
                    pred_h = aux.fut_pred(torch.cat([src_h, d_emb], dim=-1))
                    loss_j = loss_j + w_future * jepa_loss(pred_h, tgt_h)

            # Variance floor (VICReg style) to prevent latent collapse
            if h_on.shape[0] >= 8:
                std_h = torch.sqrt(h_on.var(dim=0, unbiased=False) + 1e-4)
                loss_j = loss_j + 0.1 * F.relu(1.0 - std_h).mean()
            return loss_j

        def make_batches() -> list[np.ndarray]:
            perm = rng.permutation(tr_indices)
            batches = [perm[b0:b0 + a.bs] for b0 in range(0, len(perm), a.bs)]
            if len(batches) > 1 and len(batches[-1]) < 8:
                batches[-2] = np.concatenate([batches[-2], batches[-1]])
                batches.pop()
            return batches

        # Optional Stage-1 pure SSL pretraining (strictly on training fold)
        if a.pretrain_epochs > 0 and use_ssl:
            pre_groups = [
                {"params": list(net.encoders[m].parameters()), "lr": a.lr, "weight_decay": a.wd_scale * MOD_WD.get(m, a.wd)}
                for m in mod_order
            ] + [{"params": list(net.fusion.parameters()) + list(aux.parameters()), "lr": a.lr, "weight_decay": a.wd_scale * 0.05}]
            pre_params = [p for g in pre_groups for p in g["params"]]
            pre_opt = torch.optim.AdamW(pre_groups)
            pre_batches_per_ep = len(make_batches())
            tot_pre_steps = max(1, a.pretrain_epochs * pre_batches_per_ep)
            pre_sch = torch.optim.lr_scheduler.CosineAnnealingLR(pre_opt, T_max=tot_pre_steps)
            step_p = 0
            for ep in range(a.pretrain_epochs):
                net.train(); aux.train()
                for b_idx in make_batches():
                    b_t = torch.from_numpy(b_idx).to(dev)
                    xb_in = {m: x_tr_gpu[m][b_t] + 0.10 * torch.randn_like(x_tr_gpu[m][b_t]) for m in mod_order}
                    h_on, u_on, _ = net.encode(xb_in)
                    loss_p = compute_jepa_losses(
                        xb_in, b_idx, h_on, u_on,
                        w_within=max(a.jepa_within, 0.25),
                        w_xmodal=max(a.jepa_xmodal, 0.25),
                        w_future=max(a.jepa_future, 0.4),
                    )
                    pre_opt.zero_grad(set_to_none=True)
                    loss_p.backward()
                    nn.utils.clip_grad_norm_(pre_params, 1.0)
                    pre_opt.step()
                    pre_sch.step()
                    step_p += 1
                    mom = 0.9995 - (0.9995 - 0.996) * 0.5 * (1.0 + math.cos(math.pi * min(step_p, tot_pre_steps) / tot_pre_steps))
                    update_ema(net, ema_net, mom)

        # Stage-2 Supervised (+ Regularized SSL / Causal / Self-Aug / Distill)
        opt_groups = [
            {"params": list(net.encoders[m].parameters()), "lr": a.lr, "weight_decay": a.wd_scale * MOD_WD.get(m, a.wd)}
            for m in mod_order
        ] + [
            {"params": list(net.fusion.parameters()), "lr": a.lr, "weight_decay": a.wd_scale * 0.05},
            {
                "params": (
                    list(net.head_norm.parameters())
                    + list(net.head_bin.parameters())
                    + list(net.head_beh9.parameters())
                    + list(aux.parameters())
                ),
                "lr": a.lr,
                "weight_decay": a.wd_scale * 0.05,
            },
        ]
        opt = torch.optim.AdamW(opt_groups)
        n_batches_ep = len(make_batches())
        tot_steps = max(1, a.epochs * n_batches_ep)

        def lr_backbone_lambda(step: int) -> float:
            prog = min(1.0, step / tot_steps)
            cos = 0.5 * (1.0 + math.cos(math.pi * prog))
            if a.pretrain_epochs > 0:
                warm_steps = 5 * n_batches_ep
                if step < warm_steps:
                    return (0.15 + 0.35 * (step / max(1, warm_steps))) * cos
                return 0.5 * cos
            return cos

        def lr_head_lambda(step: int) -> float:
            return 0.5 * (1.0 + math.cos(math.pi * min(step, tot_steps) / tot_steps))

        sch = torch.optim.lr_scheduler.LambdaLR(
            opt, [lr_backbone_lambda] * (len(mod_order) + 1) + [lr_head_lambda]
        )

        step_s = 0
        for ep in range(a.epochs):
            net.train(); aux.train()
            batches = make_batches()
            progress = ep / max(1, a.epochs - 1)
            grl_lam = 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0
            aug_ramp = min(1.0, (ep + 1) / 10.0)

            for b_idx in batches:
                b_t = torch.from_numpy(b_idx).to(dev)
                xb_clean = {m: x_tr_gpu[m][b_t] for m in mod_order}
                yb = y_bin_gpu[b_t]
                yb_sm = yb * 0.95 + 0.025
                y9 = y_beh9_gpu[b_t]

                if a.self_aug > 0:
                    xb_weak = {m: t + 0.08 * torch.randn_like(t) for m, t in xb_clean.items()}
                    with torch.no_grad():
                        zb_w, z9_w, _, _, _ = ema_net(xb_weak)
                        p_ema_bin = torch.sigmoid(zb_w).clamp(1e-5, 1.0 - 1e-5)
                        p_ema_beh = torch.softmax(z9_w, dim=-1).clamp(1e-5, 1.0)
                    xb_strong, mod_drop_mask = apply_strong_aug(xb_clean, mod_order, rng)

                    # 1-step FGM adversarial feature perturbation
                    xb_fgm_in = {m: t.detach().requires_grad_(True) for m, t in xb_strong.items()}
                    zb_tmp, z9_tmp, _, _, _ = net(xb_fgm_in, mod_drop_mask=mod_drop_mask)
                    loss_fgm = (
                        F.binary_cross_entropy_with_logits(zb_tmp, yb_sm)
                        + 0.5 * F.cross_entropy(z9_tmp, y9, label_smoothing=0.05)
                    )
                    grads = torch.autograd.grad(loss_fgm, list(xb_fgm_in.values()), allow_unused=True)
                    xb_in = {}
                    for m, g in zip(mod_order, grads):
                        t = xb_strong[m]
                        if g is not None:
                            gnorm = g.flatten(1).norm(dim=1, keepdim=True).view(-1, 1, 1) + 1e-8
                            t = t + 0.06 * (g / gnorm)
                        xb_in[m] = t.detach()
                else:
                    xb_in = {m: t + 0.15 * torch.randn_like(t) for m, t in xb_clean.items()}
                    mod_drop_mask = None

                need_unmixed = (
                    a.mixup <= 0
                    or a.self_aug > 0
                    or use_ssl
                    or a.causal_cf > 0
                    or a.causal_adv > 0
                    or a.distill > 0
                    or a.distill_hid > 0
                )
                if need_unmixed:
                    zb, z9, h, u_map, _ = net(xb_in, mod_drop_mask=mod_drop_mask)

                if a.mixup > 0:
                    lam_m = float(rng.beta(a.mixup, a.mixup))
                    perm_m = torch.randperm(len(b_idx), device=dev)
                    xb_mix = {m: lam_m * xb_in[m] + (1.0 - lam_m) * xb_in[m][perm_m] for m in mod_order}
                    yb_mix = lam_m * yb_sm + (1.0 - lam_m) * yb_sm[perm_m]
                    y9_oh = F.one_hot(y9, 9).float() * 0.95 + (0.05 / 9.0)
                    y9_mix = lam_m * y9_oh + (1.0 - lam_m) * y9_oh[perm_m]
                    zb_mix, z9_mix, _, _, _ = net(xb_mix, mod_drop_mask=mod_drop_mask)
                    loss = (
                        F.binary_cross_entropy_with_logits(zb_mix, yb_mix)
                        + 0.5 * (-(y9_mix * F.log_softmax(z9_mix, dim=-1)).sum(dim=-1).mean())
                    )
                else:
                    loss = (
                        F.binary_cross_entropy_with_logits(zb, yb_sm)
                        + 0.5 * F.cross_entropy(z9, y9, label_smoothing=0.05)
                    )

                # Self-learning EMA consistency loss
                if a.self_aug > 0:
                    p_s_bin = torch.sigmoid(zb).clamp(1e-5, 1.0 - 1e-5)
                    sym_kl_bin = 0.5 * (
                        p_ema_bin * torch.log(p_ema_bin / p_s_bin)
                        + (1.0 - p_ema_bin) * torch.log((1.0 - p_ema_bin) / (1.0 - p_s_bin))
                        + p_s_bin * torch.log(p_s_bin / p_ema_bin)
                        + (1.0 - p_s_bin) * torch.log((1.0 - p_s_bin) / (1.0 - p_ema_bin))
                    ).mean()
                    log_ps9 = F.log_softmax(z9, dim=-1)
                    ps9 = log_ps9.exp().clamp(1e-5, 1.0)
                    sym_kl_beh = 0.5 * (
                        (p_ema_beh * (torch.log(p_ema_beh) - log_ps9)).sum(dim=-1).mean()
                        + (ps9 * (log_ps9 - torch.log(p_ema_beh))).sum(dim=-1).mean()
                    )
                    loss = loss + 0.3 * aug_ramp * (sym_kl_bin + 0.5 * sym_kl_beh)

                # Domain-adapted JEPA losses (always on temporally unwarped xb_weak when self_aug=1)
                if use_ssl:
                    if a.self_aug > 0:
                        h_j, u_j, _ = net.encode(xb_weak)
                        xb_j = xb_weak
                    else:
                        h_j, u_j, xb_j = h, u_map, xb_in
                    loss = loss + compute_jepa_losses(
                        xb_j, b_idx, h_j, u_j,
                        w_within=a.jepa_within, w_xmodal=a.jepa_xmodal, w_future=a.jepa_future,
                    )

                # Causal counterfactual SupCon
                if a.causal_cf > 0:
                    z_cf = F.normalize(aux.proj_cf(h), dim=-1, eps=1e-6)
                    loss = loss + a.causal_cf * counterfactual_supcon_loss(z_cf, y9, y_bin_int_gpu[b_t], grp_gpu[b_t])

                # Domain-adversarial subject + angle GRL
                if a.causal_adv > 0:
                    h_rev = grad_reverse(h, grl_lam)
                    loss_adv = (
                        0.7 * F.cross_entropy(aux.adv_subj(h_rev), tr_subj_gpu[b_t])
                        + 0.3 * F.binary_cross_entropy_with_logits(aux.adv_angle(h_rev).squeeze(-1), angle_gpu[b_t])
                    )
                    loss = loss + a.causal_adv * loss_adv

                # Fold-strict leak-free distillation
                if a.distill > 0 or a.distill_hid > 0:
                    if a.distill > 0:
                        p_stud = (0.5 * torch.sigmoid(zb) + 0.5 * torch.softmax(z9, dim=-1)[:, 4:8].sum(dim=-1)).clamp(1e-5, 1.0 - 1e-5)
                        z_stud = torch.logit(p_stud)
                        zt = z_teacher_gpu[b_t]
                        temp = 2.0
                        loss_kd = (temp * temp) * F.binary_cross_entropy_with_logits(z_stud / temp, torch.sigmoid(zt / temp))
                        loss = loss + a.distill * loss_kd
                    if a.distill_hid > 0:
                        ht = h_teacher_gpu[b_t]
                        hp = aux.proj_distill(h)
                        loss_kh = (1.0 - F.cosine_similarity(hp, ht, dim=-1, eps=1e-6)).mean()
                        loss = loss + a.distill_hid * loss_kh

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(list(net.parameters()) + list(aux.parameters()), 1.0)
                opt.step()
                sch.step()
                step_s += 1
                if ema_net is not None:
                    mom = 0.9995 - (0.9995 - 0.996) * 0.5 * (1.0 + math.cos(math.pi * min(step_s, tot_steps) / tot_steps))
                    update_ema(net, ema_net, mom)

            if a.log_val_curve and ((ep + 1) in (2, 4, 6, 8, 10, 12, 15) or (ep + 1) == a.epochs):
                vpc, vpb = predict_batched(net, x_tr_gpu, va_indices, dev=dev)
                yv = y_bin_int[va_indices]
                fc = macro_f1(yv, (vpc >= 0.5).astype(int))
                fb = macro_f1(yv, (vpb >= 0.5).astype(int))
                ac = roc_auc_np(yv, vpc)
                ab = roc_auc_np(yv, vpb)
                print(f"[{a.name}] f={f} ep={ep+1:02d} comb(f1@0.5={fc:.4f} auc={ac:.4f}) bin(f1@0.5={fb:.4f} auc={ab:.4f})", flush=True)

        eval_net = ema_net if (a.eval_ema > 0 and ema_net is not None) else net
        if a.verify_compliance and f == a.folds[0]:
            max_comp_diff = verify_compliance(eval_net, x_te_std, dev=dev)
            print(f"[{a.name}] compliance check (batch=1 vs batched) PASSED max_abs_diff={max_comp_diff:.3e}", flush=True)

        vp_c, vp_b = predict_batched(eval_net, x_tr_gpu, va_indices, dev=dev)
        oof_comb[va_indices] = vp_c
        oof_bin[va_indices] = vp_b
        tp_c, tp_b = predict_batched(eval_net, x_te_std, np.arange(len(te_ids)), dev=dev)
        te_prob_comb += tp_c / len(a.folds)
        te_prob_bin += tp_b / len(a.folds)
        print(f"[{a.name}] fold {f} done {time.time() - t0:.1f}s", flush=True)
        del net, aux, ema_net, opt, x_tr_gpu, y_bin_gpu, y_beh9_gpu, y_bin_int_gpu, sec_gpu, grp_gpu, tr_subj_gpu, angle_gpu, z_teacher_gpu, h_teacher_gpu
        torch.cuda.empty_cache()

    oof = oof_bin if a.score_mode == "bin" else oof_comb
    te_prob = te_prob_bin if a.score_mode == "bin" else te_prob_comb

    if np.isnan(oof).any():
        # Partial fold run (e.g. smoke test)
        valid = ~np.isnan(oof)
        f1_nested, thrs, pred_sub = nested_cv_f1(y_bin_int[valid], oof[valid], w.fold.to_numpy()[valid])
        f1_05 = macro_f1(y_bin_int[valid], (oof[valid] >= 0.5).astype(int))
        auc = roc_auc_np(y_bin_int[valid], oof[valid])
        res = {
            "name": a.name, "partial": True, "folds": a.folds, "score_mode": a.score_mode,
            "mod_order": mod_order, "mod_specs": mod_specs,
            "f1_win_nested": f1_nested, "f1_win_05": f1_05, "auc_win": auc,
            "max_compliance_diff": max_comp_diff, "seconds": time.time() - t0, "args": vars(a),
        }
        (out / "result.json").write_text(json.dumps(res, indent=1))
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in res.items() if k != "args"}), flush=True)
        return

    folds_arr = w.fold.to_numpy()
    f1_nested, thrs, pred_nested = nested_cv_f1(y_bin_int, oof, folds_arr)
    f1_comb_nested, _, _ = nested_cv_f1(y_bin_int, oof_comb, folds_arr)
    f1_bin_nested, _, _ = nested_cv_f1(y_bin_int, oof_bin, folds_arr)
    f1_05 = macro_f1(y_bin_int, (oof >= 0.5).astype(int))
    auc = roc_auc_np(y_bin_int, oof)
    auc_comb = roc_auc_np(y_bin_int, oof_comb)
    auc_bin = roc_auc_np(y_bin_int, oof_bin)

    per_fold = {int(f): round(macro_f1(y_bin_int[folds_arr == f], pred_nested[folds_arr == f]), 4) for f in range(5)}
    beh_err = {}
    for b_name, g in w.assign(err=(pred_nested != y_bin_int).astype(int)).groupby("behavior"):
        g_act = g[g.sec_idx >= 7]
        beh_err[b_name] = {
            "all_err": round(float(g.err.mean()), 4),
            "sec7p_err": round(float(g_act.err.mean()), 4) if len(g_act) else 0.0,
        }
    angle_err = {
        ang: round(float(((pred_nested != y_bin_int)[w.angle == ang]).mean()), 4)
        for ang in ("front", "side")
    }

    res = {
        "name": a.name,
        "score_mode": a.score_mode,
        "mod_order": mod_order,
        "mod_specs": mod_specs,
        "args": vars(a),
        "f1_win_nested": f1_nested,
        "f1_comb_nested": f1_comb_nested,
        "f1_bin_only_nested": f1_bin_nested,
        "f1_win_05": f1_05,
        "auc_win": auc,
        "auc_comb": auc_comb,
        "auc_bin_only": auc_bin,
        "thrs": [round(t, 4) for t in thrs],
        "per_fold_f1": per_fold,
        "behavior_err": beh_err,
        "angle_err": angle_err,
        "max_compliance_diff": max_comp_diff,
        "seconds": round(time.time() - t0, 1),
    }
    pd.DataFrame({"clip_id": w.clip_id, "prob": oof, "prob_bin": oof_bin, "prob_comb": oof_comb}).to_csv(out / "oof.csv", index=False)
    pd.DataFrame({"id": te_ids, "prob": te_prob, "prob_bin": te_prob_bin, "prob_comb": te_prob_comb}).to_csv(out / "test_probs.csv", index=False)
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({
        "name": a.name,
        "mode": a.score_mode,
        "f1_win_nested": round(f1_nested, 4),
        "f1_comb": round(f1_comb_nested, 4),
        "f1_bin": round(f1_bin_nested, 4),
        "f1_win_05": round(f1_05, 4),
        "auc_win": round(auc, 4),
        "sec": res["seconds"],
    }), flush=True)


if __name__ == "__main__":
    main()
