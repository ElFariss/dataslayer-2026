"""Shared data access, decoding, and scoring for the ds4 campaign (development data only)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

LOGIT_SOURCES = ["exp0", "exp2a", "exp2ares", "exp1", "exp2b"]
TARGET_ONSET = 7  # campaign target: window is positive iff cheat video AND sec_idx >= 7 (LB-supported hypothesis)


def load_windows(inputs: dict) -> pd.DataFrame:
    w = pd.read_csv(Path(inputs["data"]) / "windows.csv")
    return w


def load_split(split_path) -> dict:
    s = json.loads(Path(split_path).read_text())
    if s.get("kind") != "group_kfold" or s.get("unit") != "subject":
        raise ValueError("unexpected split kind")
    return {k: int(v) for k, v in s["subject_fold"].items()}


def check_split(w: pd.DataFrame, subject_fold: dict) -> None:
    mapped = w.subject.map(subject_fold)
    if mapped.isna().any():
        raise ValueError("subject missing from frozen split")
    if (mapped.astype(int).to_numpy() != w.fold.to_numpy()).any():
        raise ValueError("windows.csv fold column disagrees with frozen split")
    if (w.groupby("video_id").fold.nunique() > 1).any():
        raise ValueError("a video spans folds")


def load_emb(inputs: dict, name: str) -> np.ndarray:
    return np.load(Path(inputs["data"]) / f"emb_{name}.npy").astype(np.float32)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    """Independent binary macro-F1 (mean of per-class F1; a class with no support and no predictions scores 0)."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(int)
    out = []
    for c in (0, 1):
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        d = 2 * tp + fp + fn
        out.append(0.0 if d == 0 else 2 * tp / d)
    return float(np.mean(out))


DECODE_KEYS = ("decode", "wthr", "agg_start", "vthr", "onset")


def decode(w: pd.DataFrame, prob: np.ndarray, rule: dict) -> np.ndarray:
    """Turn per-window probabilities into hard labels. Deterministic; shared by trials and the evaluator.

    window: label = prob >= wthr
    hybrid: video score = mean logit over sec>=agg_start; label = (score >= vthr) & (sec >= onset)
    zero:   all zeros (trivial reference)
    """
    kind = rule["decode"]
    if kind == "zero":
        return np.zeros(len(w), dtype=int)
    if kind == "after7":  # structural reference: every window from second 7 on is positive
        return (w.sec_idx.to_numpy() >= 7).astype(int)
    if kind == "window":
        return (np.asarray(prob) >= float(rule.get("wthr", 0.5))).astype(int)
    if kind == "hybrid":
        z = logit(prob)
        df = pd.DataFrame({"v": w.video_id.to_numpy(), "s": w.sec_idx.to_numpy(), "z": z})
        k = int(rule["agg_start"])
        sc = df[df.s >= k].groupby("v").z.mean()
        sc = sc.reindex(df.v.unique()).fillna(df.groupby("v").z.mean())
        vlab = df.v.map((sc >= float(rule["vthr"])).astype(int)).to_numpy()
        return (vlab * (df.s.to_numpy() >= int(rule["onset"]))).astype(int)
    raise ValueError(f"unknown decode {kind}")


def write_oof(ctx, w: pd.DataFrame, prob: np.ndarray, label: np.ndarray, rule: dict, extra: dict | None = None) -> str:
    if len(prob) != len(w) or len(label) != len(w):
        raise ValueError("OOF length mismatch")
    if not np.isfinite(prob).all():
        raise ValueError("nonfinite OOF probabilities")
    out = pd.DataFrame({"clip_id": w.clip_id, "video_id": w.video_id, "fold": w.fold, "sec_idx": w.sec_idx,
                        "prob": np.asarray(prob, dtype=np.float64), "pred": np.asarray(label, dtype=int)})
    out.to_csv(ctx.path("oof.csv"), index=False)
    ctx.save_json("decode.json", {k: rule[k] for k in DECODE_KEYS if k in rule} | {"target_onset": TARGET_ONSET})
    meta = {"prediction_type": "P(target_h2=1) per 1-s window", "class_order": [0, 1], "row_id": "clip_id",
            "seed": ctx.seed, "family": ctx.family, "params": ctx.params, **(extra or {})}
    ctx.save_json("oof_meta.json", meta)
    return "oof.csv"


def score_oof(w: pd.DataFrame, oof: pd.DataFrame, rule: dict) -> dict:
    """Evaluator core: validate IDs/coverage/folds/labels and recompute macro-F1 from saved outputs."""
    if list(oof.columns[:6]) != ["clip_id", "video_id", "fold", "sec_idx", "prob", "pred"]:
        raise ValueError("unexpected OOF schema")
    if oof.clip_id.duplicated().any():
        raise ValueError("duplicate predictions")
    if set(oof.clip_id) != set(w.clip_id) or len(oof) != len(w):
        raise ValueError("OOF coverage differs from frozen windows")
    oof = oof.set_index("clip_id").loc[w.clip_id].reset_index()
    if (oof.fold.to_numpy() != w.fold.to_numpy()).any() or (oof.video_id.to_numpy() != w.video_id.to_numpy()).any():
        raise ValueError("fold/video misalignment")
    if not np.isfinite(oof.prob.to_numpy()).all() or ((oof.prob < 0) | (oof.prob > 1)).any():
        raise ValueError("invalid probabilities")
    if not oof.pred.isin([0, 1]).all():
        raise ValueError("non-binary predictions")
    redo = decode(w, oof.prob.to_numpy(), rule)
    if (redo != oof.pred.to_numpy()).any():
        raise ValueError("saved hard labels do not match declared decode rule")
    y = ((w.label.to_numpy() == 1) & (w.sec_idx.to_numpy() >= TARGET_ONSET)).astype(int)
    if (y != w.target_h2.to_numpy()).any():
        raise ValueError("frozen target mismatch")
    pred = oof.pred.to_numpy()
    per_fold = [macro_f1(y[w.fold.to_numpy() == f], pred[w.fold.to_numpy() == f]) for f in range(5)]
    # secondary diagnostics (not optimized): per-video label hypothesis and window-only decode at 0.5
    y_video = w.label.to_numpy().astype(int)
    return {"score": macro_f1(y, pred), "per_fold": per_fold,
            "fold_mean": float(np.mean(per_fold)), "fold_std": float(np.std(per_fold)),
            "f1_video_label_hypothesis": macro_f1(y_video, pred),
            "f1_window_decode_0p5": macro_f1(y, (oof.prob.to_numpy() >= 0.5).astype(int)),
            "n": int(len(w)), "coverage": 1.0}
