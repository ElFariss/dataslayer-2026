"""Evaluation metrics, threshold optimization, and multi-slice OOF reporting for Data Slayer 4.0."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score


def compute_binary_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute binary classification metrics from probabilities in [0, 1]."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    preds = (probs >= threshold).astype(np.int64)

    acc = float(accuracy_score(y_true, preds))
    f1_macro = float(f1_score(y_true, preds, average="macro", zero_division=0))
    f1_bin = float(f1_score(y_true, preds, average="binary", zero_division=0))
    auc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) == 2 else float("nan")
    bce = float(log_loss(y_true, probs, labels=[0, 1]))
    return {
        "accuracy": acc,
        "f1_macro": f1_macro,
        "f1_binary": f1_bin,
        "roc_auc": auc,
        "log_loss": bce,
        "threshold": float(threshold),
    }


def find_best_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    metric: str = "accuracy",
) -> tuple[float, float]:
    """Grid-search probability threshold maximizing accuracy or f1_macro on OOF."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    best_t, best_val = 0.5, -1.0
    for t in np.linspace(0.20, 0.80, 121):
        preds = (probs >= t).astype(np.int64)
        val = (
            accuracy_score(y_true, preds)
            if metric == "accuracy"
            else f1_score(y_true, preds, average="macro", zero_division=0)
        )
        if val > best_val:
            best_val = float(val)
            best_t = float(t)
    return best_t, best_val


def summarize_oof_evaluation(val_clips_df: pd.DataFrame, oof_probs: np.ndarray) -> dict:
    """Evaluate OOF predictions across All clips, Active clips (sec>=7), and Video aggregates."""
    df = val_clips_df.copy().reset_index(drop=True)
    df["prob"] = np.asarray(oof_probs, dtype=np.float64)
    df["pred"] = (df["prob"] >= 0.5).astype(np.int64)
    df["correct"] = (df["pred"] == df["label"]).astype(float)

    y_all = df["label"].to_numpy(dtype=np.int64)
    p_all = df["prob"].to_numpy(dtype=np.float64)
    m_all = compute_binary_metrics(y_all, p_all, threshold=0.5)

    act_df = df[df["sec_idx"] >= 7] if "sec_idx" in df.columns else df
    y_act = act_df["label"].to_numpy(dtype=np.int64)
    p_act = act_df["prob"].to_numpy(dtype=np.float64)
    m_act = compute_binary_metrics(y_act, p_act, threshold=0.5)
    best_t, _ = find_best_threshold(y_act, p_act, metric="accuracy")
    m_act_cal = compute_binary_metrics(y_act, p_act, threshold=best_t)

    # Video-level: mean over active seconds (sec>=7) and top-3 mean over whole video
    vid_act = act_df.groupby(["video_id", "label"])["prob"].mean().reset_index()
    m_vid_act = compute_binary_metrics(vid_act["label"].to_numpy(), vid_act["prob"].to_numpy(), threshold=0.5)

    vid_top3 = (
        df.sort_values("prob", ascending=False)
        .groupby(["video_id", "label"])["prob"]
        .apply(lambda s: float(s.iloc[:3].mean()))
        .reset_index()
    )
    m_vid_top3 = compute_binary_metrics(vid_top3["label"].to_numpy(), vid_top3["prob"].to_numpy(), threshold=0.5)

    beh_acc_act = {
        f"{k[0]}/{k[1]}": round(float(v), 4)
        for k, v in act_df.groupby(["label_name", "behavior"])["correct"].mean().items()
    }
    ang_acc_act = {
        str(k): round(float(v), 4)
        for k, v in act_df.groupby("angle")["correct"].mean().items()
    }

    return {
        "all_05": m_all,
        "active_05": m_act,
        "active_cal": m_act_cal,
        "video_active_05": m_vid_act,
        "video_top3_05": m_vid_top3,
        "behavior_acc_active": beh_acc_act,
        "angle_acc_active": ang_acc_act,
        "val_df": df,
    }
