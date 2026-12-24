"""Comprehensive 7-Study Edge Distillation & Compression Ablation Suite (5-Fold Subject-Grouped CV).

Studies:
  A. Distillation Objective, Temperature (T), and Weight (alpha) Ablation
  B. Modality & Frontend Pruning (Pose+Hands vs Pose-Only vs Minimal-12)
  C. Temporal FPS Subsampling (30 -> 15 -> 10 -> 6 -> 5 -> 3 -> 2 FPS)
  D. Student Architecture & Size Scaling ("As Low As Possible": ~1 KB -> ~150 KB, Undistilled vs Distilled)
  E. Nested Feature Channel Pruning (Top-6 / 10 / 16 / 24 / All channels)
  F. Quantization Precision Ladder (FP32 -> FP16 -> INT8-PTQ -> INT8-QAT -> INT4-PTQ -> INT4-QAT)
  G. Per-Behavior Breakdown & Deployment-Only Live-Stream Causal Smoothing (1s -> 4s)

Saves:
  - edge_distill/results/all_ablations.csv
  - edge_distill/results/ablation_summary.json
  - edge_distill/work/champion_models.pkl  (folded weights + scalers + OOFs for C99 export & RAPL benchmark)
"""
from __future__ import annotations

import copy
import json
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, roc_auc_score

EDGE_DIR = Path(__file__).resolve().parent
ART_DIR = EDGE_DIR / "artifacts"
WORK_DIR = EDGE_DIR / "work"
RES_DIR = EDGE_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(EDGE_DIR))
from models import (
    NanoBiGRU,
    NanoDSTCN,
    NanoHybrid,
    PicoLinear,
    PicoMLP,
    apply_fp16_weights,
    apply_ptq_weights,
    build_clip_stats,
    count_params_and_sizes,
    set_qat_bits,
    subsample_fps,
)

# Global read-only arrays for fork-based CoW multiprocessing
G_DATA: dict[str, Any] = {}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def nested_eval(
    oof_score: np.ndarray,
    test_score: np.ndarray,
    y_rule: np.ndarray,
    y_man: np.ndarray,
    folds: np.ndarray,
    teacher_oof: np.ndarray,
    sub_ref_label: np.ndarray,
) -> dict[str, float]:
    pred_oof = np.zeros(len(oof_score), dtype=int)
    for f in np.unique(folds):
        tr, va = folds != f, folds == f
        tau_f = float(np.quantile(oof_score[tr], 1.0 - float(y_rule[tr].mean())))
        pred_oof[va] = (oof_score[va] >= tau_f).astype(int)
    tau_all = float(np.quantile(oof_score, 1.0 - float(y_rule.mean())))
    pred_te = (test_score >= tau_all).astype(int)
    sp = float(spearmanr(oof_score, teacher_oof).statistic)
    return {
        "rule_F1": round(float(f1_score(y_rule, pred_oof, average="macro")), 4),
        "vis_F1": round(float(f1_score(y_man, pred_oof, average="macro")), 4),
        "rule_AUC": round(float(roc_auc_score(y_rule, oof_score)), 4),
        "vis_AUC": round(float(roc_auc_score(y_man, oof_score)), 4),
        "spearman_teacher": round(sp, 4),
        "test_agree_teacher": round(float((pred_te == sub_ref_label).mean()), 4),
        "test_pos": int(pred_te.sum()),
        "tau": round(tau_all, 6),
    }


def build_student(arch: str, in_ch: int, stat_dim: int) -> nn.Module:
    if arch == "PicoLinear":
        return PicoLinear(stat_dim)
    if arch.startswith("PicoMLP"):
        # PicoMLP-h{H}-L{L}
        parts = arch.split("-")
        h = int(parts[1][1:])
        L = int(parts[2][1:]) if len(parts) > 2 else 1
        return PicoMLP(stat_dim, hidden=h, n_layers=L)
    if arch.startswith("NanoDSTCN"):
        # NanoDSTCN-c{C}-d{D}
        parts = arch.split("-")
        c = int(parts[1][1:])
        d = int(parts[2][1:])
        return NanoDSTCN(in_ch, ch=c, depth=d)
    if arch.startswith("NanoHybrid"):
        # NanoHybrid-c{C}-d{D}-h{H}
        parts = arch.split("-")
        c = int(parts[1][1:])
        d = int(parts[2][1:])
        h = int(parts[3][1:])
        return NanoHybrid(in_ch, stat_dim, ch=c, depth=d, stat_hidden=h)
    if arch.startswith("NanoBiGRU"):
        h = int(arch.split("-")[1][1:])
        return NanoBiGRU(in_ch, hidden=h)
    raise ValueError(f"Unknown arch: {arch}")


def compute_kd_loss(
    logits: torch.Tensor,
    beh9_rule: torch.Tensor,
    beh9_man: torch.Tensor,
    p9_t: torch.Tensor,
    pbin_t: torch.Tensor,
    loss_mode: str,
    T: float = 2.0,
    alpha: float = 0.7,
    beta_bin: float = 0.35,
) -> torch.Tensor:
    if loss_mode == "hard_rule":
        return F.cross_entropy(logits, beh9_rule)
    if loss_mode == "hard_man":
        return F.cross_entropy(logits, beh9_man)

    probs = F.softmax(logits, dim=-1)
    p_cheat = probs[:, 4:8].sum(dim=-1).clamp(1e-6, 1.0 - 1e-6)
    pbin_c = pbin_t.clamp(1e-6, 1.0 - 1e-6)

    if loss_mode == "kd_bin":
        return F.binary_cross_entropy(p_cheat, pbin_c)

    # Temperature-softened 9-class teacher targets
    t_logp = torch.log(p9_t.clamp(min=1e-6))
    t_soft = F.softmax(t_logp / T, dim=-1)
    s_logp = F.log_softmax(logits / T, dim=-1)
    kl9 = F.kl_div(s_logp, t_soft, reduction="batchmean") * (T * T)

    if loss_mode == "kd_9cls":
        return kl9
    if loss_mode == "kd_9cls_man":
        ce_man = F.cross_entropy(logits, beh9_man)
        return alpha * kl9 + (1.0 - alpha) * ce_man
    if loss_mode == "kd_hybrid":
        ce_man = F.cross_entropy(logits, beh9_man)
        bce_bin = F.binary_cross_entropy(p_cheat, pbin_c)
        return alpha * kl9 + (1.0 - alpha) * ce_man + beta_bin * bce_bin
    raise ValueError(f"Unknown loss_mode: {loss_mode}")


def train_neural_cv5(cfg: dict[str, Any]) -> dict[str, Any]:
    """Train a 5-fold subject-grouped neural student with zero validation peeking."""
    torch.set_num_threads(1)
    t0 = time.time()
    D = G_DATA

    modality = cfg["modality"]
    fps = int(cfg["fps"])
    arch = cfg["arch"]
    loss_mode = cfg.get("loss_mode", "kd_hybrid")
    T = float(cfg.get("T", 2.0))
    alpha = float(cfg.get("alpha", 0.7))
    beta_bin = float(cfg.get("beta_bin", 0.35))
    epochs = int(cfg.get("epochs", 45))
    lr = float(cfg.get("lr", 3e-3))
    wd = float(cfg.get("wd", 1.5e-2))
    seed = int(cfg.get("seed", 42))
    chan_idx = cfg.get("chan_idx", None)  # Optional channel subset
    do_quant_ladder = bool(cfg.get("do_quant_ladder", False))
    save_fold0 = bool(cfg.get("save_fold0", False))

    seq_tr = subsample_fps(D[f"tr_{modality}"], fps)
    seq_te = subsample_fps(D[f"te_{modality}"], fps)
    if chan_idx is not None:
        seq_tr = seq_tr[:, :, chan_idx]
        seq_te = seq_te[:, :, chan_idx]

    stat_tr = build_clip_stats(seq_tr)
    stat_te = build_clip_stats(seq_te)

    n_tr, seq_len, in_ch = seq_tr.shape
    stat_dim = stat_tr.shape[1]
    n_te = seq_te.shape[0]

    folds = D["fold"]
    y_rule = D["y_rule"]
    y_man = D["y_man"]
    beh9_rule = D["beh9_rule"]
    beh9_man = D["beh9_man"]
    p9_t = D["teacher_p9_oof"]
    pbin_t = D["teacher_final_oof"]
    sub_ref = D["sub_ref_label"]

    oof_p9 = np.zeros((n_tr, 9), dtype=np.float32)
    te_p9 = np.zeros((n_te, 9), dtype=np.float32)

    # Optional precision ladder OOF accumulators
    q_oof = {k: np.zeros((n_tr, 9), dtype=np.float32) for k in ("fp16", "int8_ptq", "int4_ptq", "int8_qat", "int4_qat")} if do_quant_ladder else {}
    q_te = {k: np.zeros((n_te, 9), dtype=np.float32) for k in ("fp16", "int8_ptq", "int4_ptq", "int8_qat", "int4_qat")} if do_quant_ladder else {}

    saved_artifact = None
    comp_stats = None

    for f in range(5):
        set_seed(seed + f * 17)
        tr = folds != f
        va = folds == f

        # Strict fold-only standardization
        s_mu = seq_tr[tr].mean(axis=(0, 1), keepdims=True)
        s_sd = seq_tr[tr].std(axis=(0, 1), keepdims=True) + 1e-5
        x_seq_tr = np.clip((seq_tr[tr] - s_mu) / s_sd, -6.0, 6.0)
        x_seq_va = np.clip((seq_tr[va] - s_mu) / s_sd, -6.0, 6.0)
        x_seq_te = np.clip((seq_te - s_mu) / s_sd, -6.0, 6.0)

        st_mu = stat_tr[tr].mean(axis=0, keepdims=True)
        st_sd = stat_tr[tr].std(axis=0, keepdims=True) + 1e-5
        x_st_tr = np.clip((stat_tr[tr] - st_mu) / st_sd, -6.0, 6.0)
        x_st_va = np.clip((stat_tr[va] - st_mu) / st_sd, -6.0, 6.0)
        x_st_te = np.clip((stat_te - st_mu) / st_sd, -6.0, 6.0)

        model = build_student(arch, in_ch, stat_dim)
        if comp_stats is None:
            comp_stats = count_params_and_sizes(model, seq_len=seq_len)

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

        t_seq_tr = torch.from_numpy(x_seq_tr)
        t_st_tr = torch.from_numpy(x_st_tr)
        t_b9_r = torch.from_numpy(beh9_rule[tr])
        t_b9_m = torch.from_numpy(beh9_man[tr])
        t_p9 = torch.from_numpy(p9_t[tr])
        t_pb = torch.from_numpy(pbin_t[tr])

        t_seq_va = torch.from_numpy(x_seq_va)
        t_st_va = torch.from_numpy(x_st_va)
        t_seq_te = torch.from_numpy(x_seq_te)
        t_st_te = torch.from_numpy(x_st_te)

        n_f = len(t_seq_tr)
        bs = 128
        # SWA weight averaging over final 8 epochs (zero validation peeking!)
        swa_state = None
        swa_n = 0

        for ep in range(epochs):
            model.train()
            perm = torch.randperm(n_f)
            for i in range(0, n_f, bs):
                idx = perm[i : i + bs]
                bx_s = t_seq_tr[idx]
                bx_t = t_st_tr[idx]
                # Mild Gaussian feature noise on training split only
                if ep < epochs - 8:
                    bx_s = bx_s + 0.03 * torch.randn_like(bx_s)
                    bx_t = bx_t + 0.03 * torch.randn_like(bx_t)
                opt.zero_grad(set_to_none=True)
                logits = model(bx_s, bx_t)
                loss = compute_kd_loss(logits, t_b9_r[idx], t_b9_m[idx], t_p9[idx], t_pb[idx], loss_mode, T=T, alpha=alpha, beta_bin=beta_bin)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            if ep >= epochs - 8:
                with torch.no_grad():
                    if swa_state is None:
                        swa_state = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
                    else:
                        for k, v in model.state_dict().items():
                            swa_state[k] += v.detach().float()
                    swa_n += 1

        # Load SWA weights and refresh BN stats strictly on training split!
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    v.copy_((swa_state[k] / float(swa_n)).to(v.dtype))
        model.train()
        with torch.no_grad():
            for i in range(0, n_f, 256):
                model(t_seq_tr[i : i + 256], t_st_tr[i : i + 256])
        model.eval()

        folded = model.fold_bn()
        with torch.no_grad():
            oof_p9[va] = F.softmax(folded(t_seq_va, t_st_va), dim=-1).numpy()
            te_p9 += F.softmax(folded(t_seq_te, t_st_te), dim=-1).numpy() / 5.0

        # Optional Quantization Precision Ladder (FP16, INT8-PTQ, INT4-PTQ, INT8-QAT, INT4-QAT)
        m_int8_qat_fold = None
        if do_quant_ladder:
            m16 = apply_fp16_weights(folded)
            m8p = apply_ptq_weights(folded, bits=8)
            m4p = apply_ptq_weights(folded, bits=4)
            with torch.no_grad():
                for tag, mq in (("fp16", m16), ("int8_ptq", m8p), ("int4_ptq", m4p)):
                    q_oof[tag][va] = F.softmax(mq(t_seq_va, t_st_va), dim=-1).numpy()
                    q_te[tag] += F.softmax(mq(t_seq_te, t_st_te), dim=-1).numpy() / 5.0

            # QAT fine-tuning (12 epochs) for INT8 and INT4
            for qbits, qtag in ((8, "int8_qat"), (4, "int4_qat")):
                mq = copy.deepcopy(folded)
                set_qat_bits(mq, qbits)
                qopt = torch.optim.AdamW(mq.parameters(), lr=lr * 0.18, weight_decay=wd * 0.5)
                qsch = torch.optim.lr_scheduler.CosineAnnealingLR(qopt, T_max=12, eta_min=lr * 0.01)
                for qep in range(12):
                    mq.train()
                    perm = torch.randperm(n_f)
                    for i in range(0, n_f, bs):
                        idx = perm[i : i + bs]
                        qopt.zero_grad(set_to_none=True)
                        logits = mq(t_seq_tr[idx], t_st_tr[idx])
                        loss = compute_kd_loss(logits, t_b9_r[idx], t_b9_m[idx], t_p9[idx], t_pb[idx], loss_mode, T=T, alpha=alpha, beta_bin=beta_bin)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(mq.parameters(), 2.0)
                        qopt.step()
                    qsch.step()
                mq_real = apply_ptq_weights(mq, bits=qbits)
                if qbits == 8:
                    m_int8_qat_fold = mq_real
                with torch.no_grad():
                    q_oof[qtag][va] = F.softmax(mq_real(t_seq_va, t_st_va), dim=-1).numpy()
                    q_te[qtag] += F.softmax(mq_real(t_seq_te, t_st_te), dim=-1).numpy() / 5.0

        if save_fold0 and f == 0:
            saved_artifact = {
                "arch": arch,
                "modality": modality,
                "fps": fps,
                "in_ch": in_ch,
                "stat_dim": stat_dim,
                "seq_len": seq_len,
                "chan_idx": chan_idx,
                "s_mu": s_mu.astype(np.float32),
                "s_sd": s_sd.astype(np.float32),
                "st_mu": st_mu.astype(np.float32),
                "st_sd": st_sd.astype(np.float32),
                "folded_state_dict": {k: v.detach().cpu().numpy() for k, v in folded.state_dict().items()},
                "qat8_state_dict": {k: v.detach().cpu().numpy() for k, v in m_int8_qat_fold.state_dict().items()} if m_int8_qat_fold is not None else None,
            }

    oof_score = oof_p9[:, 4:8].sum(axis=1)
    te_score = te_p9[:, 4:8].sum(axis=1)
    met = nested_eval(oof_score, te_score, y_rule, y_man, folds, pbin_t, sub_ref)

    quant_metrics = {}
    if do_quant_ladder:
        for k in ("fp16", "int8_ptq", "int4_ptq", "int8_qat", "int4_qat"):
            quant_metrics[k] = nested_eval(q_oof[k][:, 4:8].sum(1), q_te[k][:, 4:8].sum(1), y_rule, y_man, folds, pbin_t, sub_ref)

    return {
        "study": cfg["study"],
        "name": cfg["name"],
        "arch": arch,
        "modality": modality,
        "fps": fps,
        "in_ch": in_ch,
        "loss_mode": loss_mode,
        "T": T,
        "alpha": alpha,
        **met,
        **comp_stats,
        "train_sec": round(time.time() - t0, 2),
        "quant_metrics": quant_metrics,
        "oof_score": oof_score.astype(np.float32) if cfg.get("keep_oof", False) else None,
        "te_score": te_score.astype(np.float32) if cfg.get("keep_oof", False) else None,
        "saved_artifact": saved_artifact,
    }


def lgbm_tree_complexity(booster: lgb.Booster) -> dict[str, Any]:
    dump = booster.dump_model()
    n_nodes = 0
    n_leaves = 0
    n_trees = len(dump["tree_info"])
    max_depth_seen = 0

    def _walk(node: dict, depth: int):
        nonlocal n_nodes, n_leaves, max_depth_seen
        max_depth_seen = max(max_depth_seen, depth)
        if "split_index" in node:
            n_nodes += 1
            _walk(node["left_child"], depth + 1)
            _walk(node["right_child"], depth + 1)
        else:
            n_leaves += 1

    for t in dump["tree_info"]:
        _walk(t["tree_structure"], 0)
    # Compact C99 / quantized binary tree representation:
    # Each internal node: split_feature(uint16) + threshold(float32) + left/right idx(2*uint16) = 10B; leaf: float32 = 4B
    bytes_fp32 = n_nodes * 10 + n_leaves * 4
    bytes_int8 = n_nodes * 6 + n_leaves * 2  # uint16 feat + int16 thresh + 2*uint8/16 child
    # Avg path length ~ depth -> ~max_depth comparisons per tree
    macs_equiv = n_trees * max_depth_seen
    return {
        "params": int(n_nodes + n_leaves),
        "macs": int(macs_equiv),
        "kb_fp32": round(bytes_fp32 / 1024.0, 3),
        "kb_fp16": round((n_nodes * 8 + n_leaves * 2) / 1024.0, 3),
        "kb_int8": round(bytes_int8 / 1024.0, 3),
        "kb_int4": round(bytes_int8 / 1024.0, 3),
        "bytes_int8": int(bytes_int8),
        "bytes_int4": int(bytes_int8),
        "n_trees": n_trees,
        "n_nodes": n_nodes,
        "n_leaves": n_leaves,
    }


def train_gbdt_cv5(cfg: dict[str, Any]) -> dict[str, Any]:
    """Train 5-fold subject-grouped Distilled (soft-logit L2) or Undistilled (hard binary) Tiny LightGBM."""
    t0 = time.time()
    D = G_DATA
    modality = cfg["modality"]
    fps = int(cfg["fps"])
    n_trees = int(cfg["n_trees"])
    max_depth = int(cfg["max_depth"])
    num_leaves = int(cfg["num_leaves"])
    loss_mode = cfg.get("loss_mode", "kd_logit")  # "kd_logit" | "hard_man" | "hard_rule"
    chan_idx = cfg.get("chan_idx", None)
    save_fold0 = bool(cfg.get("save_fold0", False))

    seq_tr = subsample_fps(D[f"tr_{modality}"], fps)
    seq_te = subsample_fps(D[f"te_{modality}"], fps)
    if chan_idx is not None:
        seq_tr = seq_tr[:, :, chan_idx]
        seq_te = seq_te[:, :, chan_idx]
    X_tr = build_clip_stats(seq_tr)
    X_te = build_clip_stats(seq_te)

    folds = D["fold"]
    y_rule = D["y_rule"]
    y_man = D["y_man"]
    pbin_t = D["teacher_final_oof"]
    sub_ref = D["sub_ref_label"]

    # Soft log-odds target from 0.9031 teacher
    p_clip = np.clip(pbin_t, 1e-3, 1.0 - 1e-3)
    y_logit = np.log(p_clip / (1.0 - p_clip)).astype(np.float32)

    oof_score = np.zeros(len(X_tr), dtype=np.float32)
    te_score = np.zeros(len(X_te), dtype=np.float32)
    comp = None
    saved_artifact = None

    for f in range(5):
        tr, va = folds != f, folds == f
        common_kw = dict(
            n_estimators=n_trees,
            learning_rate=0.07 if n_trees <= 60 else 0.045,
            max_depth=max_depth,
            num_leaves=num_leaves,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            random_state=42 + f,
            n_jobs=1,
            verbose=-1,
        )
        if loss_mode == "kd_logit":
            m = lgb.LGBMRegressor(**common_kw)
            m.fit(X_tr[tr], y_logit[tr])
            va_raw = m.predict(X_tr[va])
            te_raw = m.predict(X_te)
            oof_score[va] = 1.0 / (1.0 + np.exp(-np.clip(va_raw, -12.0, 12.0)))
            te_score += (1.0 / (1.0 + np.exp(-np.clip(te_raw, -12.0, 12.0)))) / 5.0
        else:
            y_tgt = y_man if loss_mode == "hard_man" else y_rule
            m = lgb.LGBMClassifier(**common_kw)
            m.fit(X_tr[tr], y_tgt[tr])
            oof_score[va] = m.predict_proba(X_tr[va])[:, 1]
            te_score += m.predict_proba(X_te)[:, 1] / 5.0

        if comp is None:
            comp = lgbm_tree_complexity(m.booster_)
        if save_fold0 and f == 0:
            saved_artifact = {
                "arch": cfg["arch"],
                "modality": modality,
                "fps": fps,
                "in_ch": int(seq_tr.shape[-1]),
                "stat_dim": int(X_tr.shape[1]),
                "loss_mode": loss_mode,
                "dump_model": m.booster_.dump_model(),
                "sample_x_te": X_te[:64].astype(np.float32),
                "sample_raw_pred": (m.predict(X_te[:64]) if loss_mode == "kd_logit" else m.predict(X_te[:64], raw_score=True)).astype(np.float32),
            }

    met = nested_eval(oof_score, te_score, y_rule, y_man, folds, pbin_t, sub_ref)
    return {
        "study": cfg["study"],
        "name": cfg["name"],
        "arch": cfg["arch"],
        "modality": modality,
        "fps": fps,
        "in_ch": int(seq_tr.shape[-1]),
        "loss_mode": loss_mode,
        "T": 0.0,
        "alpha": 1.0 if loss_mode == "kd_logit" else 0.0,
        **met,
        **{k: v for k, v in comp.items() if k not in ("n_trees", "n_nodes", "n_leaves")},
        "train_sec": round(time.time() - t0, 2),
        "quant_metrics": {},
        "oof_score": oof_score.astype(np.float32) if cfg.get("keep_oof", False) else None,
        "te_score": te_score.astype(np.float32) if cfg.get("keep_oof", False) else None,
        "saved_artifact": saved_artifact,
    }


def _worker(cfg: dict[str, Any]) -> dict[str, Any]:
    if cfg["kind"] == "gbdt":
        return train_gbdt_cv5(cfg)
    return train_neural_cv5(cfg)


def compute_channel_ranking(modality: str, fps: int) -> list[int]:
    """Compute nested-average LightGBM gain importance per channel on train folds for Study E."""
    D = G_DATA
    seq_tr = subsample_fps(D[f"tr_{modality}"], fps)
    X = build_clip_stats(seq_tr)
    C = seq_tr.shape[-1]
    p_clip = np.clip(D["teacher_final_oof"], 1e-3, 1.0 - 1e-3)
    y_logit = np.log(p_clip / (1.0 - p_clip))
    ch_imp = np.zeros(C, dtype=np.float64)
    for f in range(5):
        tr = D["fold"] != f
        m = lgb.LGBMRegressor(
            n_estimators=120, learning_rate=0.05, max_depth=4, num_leaves=15,
            min_child_samples=30, subsample=0.8, colsample_bytree=0.8, random_state=42 + f, n_jobs=2, verbose=-1,
        )
        m.fit(X[tr], y_logit[tr])
        imp = m.booster_.feature_importance(importance_type="gain")
        # 8 stats concatenated per channel: shape (8, C)
        ch_imp += imp.reshape(8, C).sum(axis=0) / 5.0
    return np.argsort(-ch_imp).tolist()


def evaluate_per_behavior_and_causal_stream(
    oof_dict: dict[str, np.ndarray],
    D: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Study G: Per-behavior OOF recall/error + Deployment-only causal streaming smoothing."""
    y_rule = D["y_rule"]
    y_man = D["y_man"]
    folds = D["fold"]
    behaviors = D["behavior"]
    video_ids = D["video_id"]
    sec_idx = D["sec_idx"]

    per_beh = {}
    causal_stream = {}

    for name, score in oof_dict.items():
        # Nested prior-matched prediction (strictly 1-second isolated)
        pred = np.zeros(len(score), dtype=int)
        for f in np.unique(folds):
            tr, va = folds != f, folds == f
            tau_f = float(np.quantile(score[tr], 1.0 - float(y_rule[tr].mean())))
            pred[va] = (score[va] >= tau_f).astype(int)

        beh_rows = {}
        for b in sorted(np.unique(behaviors)):
            m = behaviors == b
            # Error rate vs manual visibility label & vs rule label
            beh_rows[str(b)] = {
                "n": int(m.sum()),
                "rule_err": round(float((pred[m] != y_rule[m]).mean()), 4),
                "vis_err": round(float((pred[m] != y_man[m]).mean()), 4),
                "pred_pos_rate": round(float(pred[m].mean()), 4),
            }
        per_beh[name] = beh_rows

        # Deployment-only strictly CAUSAL streaming smoothing on OOF video timelines
        # (Not allowed in Kaggle 1-s test; strictly for live on-device proctoring deployment!)
        df_v = pd.DataFrame({"vid": video_ids, "sec": sec_idx, "idx": np.arange(len(score)), "sc": score})
        df_v = df_v.sort_values(["vid", "sec"])
        stream_res = {}
        for win in (1, 2, 3, 4):
            sm = np.zeros(len(score), dtype=np.float32)
            if win == 1:
                sm = score.copy()
            else:
                # Strictly causal rolling mean over current + past (win-1) seconds
                for _, grp in df_v.groupby("vid", sort=False):
                    vals = grp["sc"].to_numpy(np.float32)
                    idxs = grp["idx"].to_numpy(np.int64)
                    out_v = np.empty_like(vals)
                    for i in range(len(vals)):
                        lo = max(0, i - win + 1)
                        out_v[i] = vals[lo : i + 1].mean()
                    sm[idxs] = out_v
            pred_s = np.zeros(len(sm), dtype=int)
            for f in np.unique(folds):
                tr, va = folds != f, folds == f
                tau_f = float(np.quantile(sm[tr], 1.0 - float(y_rule[tr].mean())))
                pred_s[va] = (sm[va] >= tau_f).astype(int)
            # Peeking manual error specifically
            pk = behaviors == "Repeated_Peeking"
            stream_res[f"{win}s"] = {
                "rule_F1": round(float(f1_score(y_rule, pred_s, average="macro")), 4),
                "vis_F1": round(float(f1_score(y_man, pred_s, average="macro")), 4),
                "rule_AUC": round(float(roc_auc_score(y_rule, sm)), 4),
                "vis_AUC": round(float(roc_auc_score(y_man, sm)), 4),
                "peeking_vis_err": round(float((pred_s[pk] != y_man[pk]).mean()), 4),
            }
        causal_stream[name] = stream_res

    return per_beh, causal_stream


def main():
    t0 = time.time()
    print("[INFO] Loading teacher targets and isolated edge features...", flush=True)
    zt = np.load(ART_DIR / "teacher_9class_targets.npz", allow_pickle=True)
    zf = np.load(WORK_DIR / "edge_features_30f.npz", allow_pickle=True)

    for k in zt.files:
        G_DATA[k] = zt[k].astype(np.float32) if k in ("teacher_p9_oof", "teacher_p9_test", "teacher_final_oof", "teacher_final_test") else zt[k]
    for k in zf.files:
        if k.startswith(("tr_", "te_")):
            G_DATA[k] = zf[k].astype(np.float32)

    # Channel ranking for Study E (pose_only_rich48 at 10 FPS)
    ch_rank_p48 = compute_channel_ranking("pose_only_rich48", fps=10)
    print(f"[INFO] Top-10 pose_only_rich48 channels: {ch_rank_p48[:10]}", flush=True)

    tasks: list[dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # STUDY A: Distillation Objective, Temperature (T), & Alpha Ablation
    # Fixed backbone: NanoDSTCN-c24-d2 on pose_only_rich48 @ 10 FPS (~11 KB INT8)
    # -------------------------------------------------------------------------
    for lmode, T_v, a_v, b_v, lbl in [
        ("hard_rule",   1.0, 0.0, 0.0,  "A1_Hard_Rule_Only"),
        ("hard_man",    1.0, 0.0, 0.0,  "A2_Hard_Manual_Only"),
        ("kd_bin",      1.0, 1.0, 1.0,  "A3_KD_Binary_Teacher"),
        ("kd_9cls",     2.0, 1.0, 0.0,  "A4_KD_9Class_T2"),
        ("kd_9cls_man", 2.0, 0.7, 0.0,  "A5_KD_9Class+Manual_a0.7"),
        ("kd_hybrid",   1.0, 0.7, 0.35, "A6_KD_Hybrid_T1"),
        ("kd_hybrid",   2.0, 0.7, 0.35, "A7_KD_Hybrid_T2_a0.7"),
        ("kd_hybrid",   3.0, 0.7, 0.35, "A8_KD_Hybrid_T3_a0.7"),
        ("kd_hybrid",   4.0, 0.7, 0.35, "A9_KD_Hybrid_T4_a0.7"),
        ("kd_hybrid",   2.0, 0.3, 0.35, "A10_KD_Hybrid_T2_a0.3"),
        ("kd_hybrid",   2.0, 0.5, 0.35, "A11_KD_Hybrid_T2_a0.5"),
        ("kd_hybrid",   2.0, 0.9, 0.35, "A12_KD_Hybrid_T2_a0.9"),
        ("kd_hybrid",   2.0, 1.0, 0.35, "A13_KD_Hybrid_T2_a1.0_PureKD"),
    ]:
        tasks.append(dict(
            kind="neural", study="A_DistillLoss", name=lbl,
            arch="NanoDSTCN-c24-d2", modality="pose_only_rich48", fps=10,
            loss_mode=lmode, T=T_v, alpha=a_v, beta_bin=b_v,
        ))

    # -------------------------------------------------------------------------
    # STUDY B: Modality & Frontend Pruning (5 modalities × 3 families @ 10 FPS)
    # -------------------------------------------------------------------------
    for mod in ("pose_hands_rich56", "pose_hands28", "pose_only_rich48", "pose_only26", "pose_min12"):
        tasks.append(dict(kind="neural", study="B_Modality", name=f"B_DSTCN24_{mod}", arch="NanoDSTCN-c24-d2", modality=mod, fps=10, loss_mode="kd_hybrid", T=2.0, alpha=0.7, beta_bin=0.35))
        tasks.append(dict(kind="neural", study="B_Modality", name=f"B_Hybrid16_{mod}", arch="NanoHybrid-c16-d2-h24", modality=mod, fps=10, loss_mode="kd_hybrid", T=2.0, alpha=0.7, beta_bin=0.35))
        tasks.append(dict(kind="gbdt",   study="B_Modality", name=f"B_GBDT50d4_{mod}", arch="GBDT-50t-d4", modality=mod, fps=10, n_trees=50, max_depth=4, num_leaves=12, loss_mode="kd_logit"))

    # -------------------------------------------------------------------------
    # STUDY C: Temporal FPS Subsampling (30 -> 15 -> 10 -> 6 -> 5 -> 3 -> 2 FPS)
    # -------------------------------------------------------------------------
    for fps_v in (30, 15, 10, 6, 5, 3, 2):
        tasks.append(dict(kind="neural", study="C_FPS", name=f"C_PoseOnly48_Hybrid16_{fps_v}fps", arch="NanoHybrid-c16-d2-h24", modality="pose_only_rich48", fps=fps_v, loss_mode="kd_hybrid", T=2.0, alpha=0.7, beta_bin=0.35))
        tasks.append(dict(kind="neural", study="C_FPS", name=f"C_PoseHands56_Hybrid16_{fps_v}fps", arch="NanoHybrid-c16-d2-h24", modality="pose_hands_rich56", fps=fps_v, loss_mode="kd_hybrid", T=2.0, alpha=0.7, beta_bin=0.35))
        tasks.append(dict(kind="gbdt",   study="C_FPS", name=f"C_PoseOnly48_GBDT50_{fps_v}fps", arch="GBDT-50t-d4", modality="pose_only_rich48", fps=fps_v, n_trees=50, max_depth=4, num_leaves=12, loss_mode="kd_logit"))

    # -------------------------------------------------------------------------
    # STUDY D: Student Architecture & Size Scaling ("As Low As Possible")
    # Comparing BOTH Distilled (KD) AND Undistilled (Hard Manual) on pose_only_rich48 @ 6 FPS (ultra-low power!)
    # AND top Pareto champions on pose_only26 @ 6 FPS & pose_hands_rich56 @ 10 FPS!
    # -------------------------------------------------------------------------
    scale_neural = [
        # Ultra-tiny pose_only26 @ 6 FPS (minimum possible size & latency!)
        ("D_PicoLinear_p26_6fps_KD",       "PicoLinear",            "pose_only26",       6,  "kd_hybrid", True,  True,  True),
        ("D_PicoLinear_p26_6fps_Hard",     "PicoLinear",            "pose_only26",       6,  "hard_man",  False, False, False),
        ("D_PicoMLP_h12_p26_6fps_KD",      "PicoMLP-h12-L1",        "pose_only26",       6,  "kd_hybrid", True,  True,  True),
        ("D_PicoMLP_h16_p26_6fps_KD",      "PicoMLP-h16-L1",        "pose_only26",       6,  "kd_hybrid", True,  True,  True),
        ("D_PicoMLP_h32_p26_6fps_KD",      "PicoMLP-h32-L1",        "pose_only26",       6,  "kd_hybrid", True,  True,  True),
        ("D_PicoMLP_h32_p26_6fps_Hard",    "PicoMLP-h32-L1",        "pose_only26",       6,  "hard_man",  False, False, False),
        ("D_PicoMLP_h48_L2_p48_6fps_KD",   "PicoMLP-h48-L2",        "pose_only_rich48",  6,  "kd_hybrid", True,  True,  True),
        ("D_NanoDSTCN_c8_d1_p26_6fps_KD",  "NanoDSTCN-c8-d1",       "pose_only26",       6,  "kd_hybrid", True,  True,  True),
        ("D_NanoDSTCN_c12_d2_p26_6fps_KD", "NanoDSTCN-c12-d2",      "pose_only26",       6,  "kd_hybrid", True,  True,  True),
        ("D_NanoDSTCN_c16_d2_p26_6fps_KD", "NanoDSTCN-c16-d2",      "pose_only26",       6,  "kd_hybrid", True,  True,  True),
        ("D_NanoDSTCN_c24_d2_p48_6fps_KD", "NanoDSTCN-c24-d2",      "pose_only_rich48",  6,  "kd_hybrid", True,  True,  True),
        ("D_NanoDSTCN_c24_d2_p48_6fps_Hard","NanoDSTCN-c24-d2",     "pose_only_rich48",  6,  "hard_man",  False, False, False),
        ("D_NanoDSTCN_c32_d3_p48_10fps_KD","NanoDSTCN-c32-d3",      "pose_only_rich48", 10,  "kd_hybrid", True,  True,  True),
        ("D_NanoHybrid_c12_h16_p26_6fps_KD","NanoHybrid-c12-d2-h16","pose_only26",       6,  "kd_hybrid", True,  True,  True),
        ("D_NanoHybrid_c16_h24_p48_6fps_KD","NanoHybrid-c16-d2-h24","pose_only_rich48",  6,  "kd_hybrid", True,  True,  True),
        ("D_NanoHybrid_c16_h24_p48_6fps_Hard","NanoHybrid-c16-d2-h24","pose_only_rich48",6, "hard_man",  False, False, False),
        ("D_NanoHybrid_c24_h32_p48_10fps_KD","NanoHybrid-c24-d2-h32","pose_only_rich48",10,  "kd_hybrid", True,  True,  True),
        ("D_NanoHybrid_c32_h48_ph56_10fps_KD","NanoHybrid-c32-d3-h48","pose_hands_rich56",10,"kd_hybrid", True,  True,  True),
        ("D_NanoHybrid_c32_h48_ph56_30fps_KD","NanoHybrid-c32-d3-h48","pose_hands_rich56",30,"kd_hybrid", True,  False, True),
        ("D_NanoBiGRU_h16_p26_6fps_KD",    "NanoBiGRU-h16",         "pose_only26",       6,  "kd_hybrid", False, True,  True),
        ("D_NanoBiGRU_h32_p48_10fps_KD",   "NanoBiGRU-h32",         "pose_only_rich48", 10,  "kd_hybrid", False, True,  True),
        ("D_NanoBiGRU_h32_p48_10fps_Hard", "NanoBiGRU-h32",         "pose_only_rich48", 10,  "hard_man",  False, False, False),
    ]
    for nm, arch, mod, fps_v, lm, do_q, sv0, keep_o in scale_neural:
        tasks.append(dict(
            kind="neural", study="D_ArchScale", name=nm, arch=arch, modality=mod, fps=fps_v,
            loss_mode=lm, T=2.0, alpha=0.7, beta_bin=0.35,
            do_quant_ladder=do_q, save_fold0=sv0, keep_oof=keep_o,
        ))

    scale_gbdt = [
        ("D_GBDT_10t_d3_p26_6fps_KD",    "GBDT-10t-d3",  "pose_only26",      6,  10, 3,  8, "kd_logit", True,  True),
        ("D_GBDT_25t_d3_p26_6fps_KD",    "GBDT-25t-d3",  "pose_only26",      6,  25, 3,  8, "kd_logit", True,  True),
        ("D_GBDT_25t_d3_p26_6fps_Hard",  "GBDT-25t-d3",  "pose_only26",      6,  25, 3,  8, "hard_man", False, False),
        ("D_GBDT_50t_d4_p48_6fps_KD",    "GBDT-50t-d4",  "pose_only_rich48", 6,  50, 4, 12, "kd_logit", True,  True),
        ("D_GBDT_50t_d4_p48_6fps_Hard",  "GBDT-50t-d4",  "pose_only_rich48", 6,  50, 4, 12, "hard_man", False, False),
        ("D_GBDT_100t_d4_p48_10fps_KD",  "GBDT-100t-d4", "pose_only_rich48",10, 100, 4, 15, "kd_logit", True,  True),
        ("D_GBDT_150t_d4_ph56_10fps_KD", "GBDT-150t-d4", "pose_hands_rich56",10,150, 4, 15, "kd_logit", True,  True),
        ("D_GBDT_150t_d4_ph56_10fps_Hard","GBDT-150t-d4","pose_hands_rich56",10,150, 4, 15, "hard_man", False, False),
    ]
    for nm, arch, mod, fps_v, nt, md, nl, lm, sv0, keep_o in scale_gbdt:
        tasks.append(dict(
            kind="gbdt", study="D_ArchScale", name=nm, arch=arch, modality=mod, fps=fps_v,
            n_trees=nt, max_depth=md, num_leaves=nl, loss_mode=lm, save_fold0=sv0, keep_oof=keep_o,
        ))

    # -------------------------------------------------------------------------
    # STUDY E: Nested Channel Pruning (Top-6 / 10 / 16 / 24 / 32 / 48 channels @ 6 FPS)
    # -------------------------------------------------------------------------
    for k_ch in (6, 10, 16, 24, 32, 48):
        sub_idx = ch_rank_p48[:k_ch]
        tasks.append(dict(
            kind="neural", study="E_ChanPrune", name=f"E_DSTCN16_top{k_ch}_6fps",
            arch="NanoDSTCN-c16-d2", modality="pose_only_rich48", fps=6,
            chan_idx=sub_idx, loss_mode="kd_hybrid", T=2.0, alpha=0.7, beta_bin=0.35,
            do_quant_ladder=(k_ch in (10, 16)), save_fold0=(k_ch in (10, 16)), keep_oof=(k_ch == 16),
        ))
        tasks.append(dict(
            kind="neural", study="E_ChanPrune", name=f"E_PicoMLP16_top{k_ch}_6fps",
            arch="PicoMLP-h16-L1", modality="pose_only_rich48", fps=6,
            chan_idx=sub_idx, loss_mode="kd_hybrid", T=2.0, alpha=0.7, beta_bin=0.35,
            do_quant_ladder=(k_ch == 10), save_fold0=(k_ch == 10), keep_oof=(k_ch == 10),
        ))

    print(f"[INFO] Launching {len(tasks)} 5-fold CV experiments across 8 CPU workers...", flush=True)
    ctx = mp.get_context("fork")
    results = []
    with ctx.Pool(8) as pool:
        for idx, res in enumerate(pool.imap_unordered(_worker, tasks), 1):
            results.append(res)
            if idx % 10 == 0 or idx == len(tasks):
                print(
                    f"  [{idx:2d}/{len(tasks)}] {res['name']:36s} | RuleF1={res['rule_F1']:.4f} VisF1={res['vis_F1']:.4f} "
                    f"VisAUC={res['vis_AUC']:.4f} | INT8={res['kb_int8']:6.2f} KB | MACs={res['macs']:7d} ({res['train_sec']:.1f}s)",
                    flush=True,
                )

    # Sort deterministically by study & name
    results.sort(key=lambda r: (r["study"], r["name"]))

    # Save flat CSV table
    csv_cols = [
        "study", "name", "arch", "modality", "fps", "in_ch", "loss_mode", "T", "alpha",
        "rule_F1", "vis_F1", "rule_AUC", "vis_AUC", "spearman_teacher", "test_agree_teacher", "test_pos",
        "params", "macs", "kb_fp32", "kb_fp16", "kb_int8", "kb_int4", "train_sec",
    ]
    df_res = pd.DataFrame([{c: r[c] for c in csv_cols} for r in results])
    df_res.to_csv(RES_DIR / "all_ablations.csv", index=False)

    # Study F: Extract full quantization precision ladder table
    quant_rows = []
    for r in results:
        if r["quant_metrics"]:
            base_row = {
                "name": r["name"], "arch": r["arch"], "modality": r["modality"], "fps": r["fps"],
                "fp32_kb": r["kb_fp32"], "fp32_ruleF1": r["rule_F1"], "fp32_visF1": r["vis_F1"], "fp32_visAUC": r["vis_AUC"],
                "fp16_kb": r["kb_fp16"], "int8_kb": r["kb_int8"], "int4_kb": r["kb_int4"],
            }
            for qk, qm in r["quant_metrics"].items():
                base_row[f"{qk}_ruleF1"] = qm["rule_F1"]
                base_row[f"{qk}_visF1"] = qm["vis_F1"]
                base_row[f"{qk}_visAUC"] = qm["vis_AUC"]
            quant_rows.append(base_row)
    df_quant = pd.DataFrame(quant_rows)
    df_quant.to_csv(RES_DIR / "quantization_ladder.csv", index=False)

    # Study G: Per-behavior & deployment-only causal streaming smoothing on Teacher + Pareto champions
    oof_compare = {"Teacher_0.9031_37runs": G_DATA["teacher_final_oof"]}
    for r in results:
        if r["oof_score"] is not None:
            oof_compare[r["name"]] = r["oof_score"]
    per_beh, causal_stream = evaluate_per_behavior_and_causal_stream(oof_compare, G_DATA)

    # Save champion artifacts for C99 export + Intel RAPL hardware power/latency benchmark
    champions = {}
    for r in results:
        if r["saved_artifact"] is not None:
            champions[r["name"]] = {
                "meta": {c: r[c] for c in csv_cols},
                "quant_metrics": r["quant_metrics"],
                "artifact": r["saved_artifact"],
            }
    with open(WORK_DIR / "champion_models.pkl", "wb") as f:
        pickle.dump(champions, f)

    summary = {
        "n_experiments": len(results),
        "elapsed_sec": round(time.time() - t0, 1),
        "top10_pose48_channels": ch_rank_p48[:10],
        "per_behavior_oof": per_beh,
        "causal_stream_deployment_bonus": causal_stream,
        "quantization_ladder": quant_rows,
    }
    with open(RES_DIR / "ablation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[DONE] Completed all {len(results)} 5-fold CV ablation experiments in {time.time() - t0:.1f}s!", flush=True)
    print("\n=== TOP 12 PARETO CANDIDATES BY VIS_F1 ===")
    print(df_res.sort_values("vis_F1", ascending=False)[["name", "modality", "fps", "rule_F1", "vis_F1", "vis_AUC", "kb_int8", "macs"]].head(12).to_string(index=False))
    print("\n=== ULTRA-MICRO (< 10 KB INT8) TOP 10 BY VIS_F1 ===")
    print(df_res[df_res["kb_int8"] <= 10.0].sort_values("vis_F1", ascending=False)[["name", "modality", "fps", "rule_F1", "vis_F1", "vis_AUC", "kb_int8", "macs"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
