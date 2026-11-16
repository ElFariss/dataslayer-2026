"""Experiment 4: Cross-experiment leaderboard, OOF probability blending, calibration, and submission verification."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.runtime_env import configure_threads

configure_threads(1)

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.folds import build_test_index
from src.metrics import compute_binary_metrics, find_best_threshold, summarize_oof_evaluation


CANDIDATES = [
    ("exp0_dinov3_baseline", "artifacts/results/exp0_best_oof.csv", "artifacts/results/exp0_best_test_probs.npy"),
    ("exp2a_frozen_temporal", "artifacts/results/exp2a_best_oof.csv", "artifacts/results/exp2a_best_test_probs.npy"),
    ("exp2a_residual", "artifacts/results/exp2a_residual_best_oof.csv", "artifacts/results/exp2a_residual_best_test_probs.npy"),
    ("exp1_dinov3_lora", "artifacts/results/exp1_dinov3_lora_oof.csv", "artifacts/results/exp1_dinov3_lora_test_probs.npy"),
    ("exp2b_dinov3_lora_temporal", "artifacts/results/exp2b_dinov3_lora_temporal_oof.csv", "artifacts/results/exp2b_dinov3_lora_temporal_test_probs.npy"),
    ("exp3_vjepa2", "artifacts/results/exp3_vjepa2_oof.csv", "artifacts/results/exp3_vjepa2_test_probs.npy"),
]


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-5, 1.0 - 1e-5)
    return np.log(p / (1.0 - p))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def main() -> None:
    test_df = build_test_index()
    loaded = []
    ref_keys = None
    leaderboard = []

    for name, oof_path, te_path in CANDIDATES:
        op, tp = Path(oof_path), Path(te_path)
        if not op.exists() or not tp.exists():
            print(f"[SKIP] {name}: missing {op} or {tp}", flush=True)
            continue
        df = pd.read_csv(op)
        te_p = np.load(tp)
        # Align rows deterministically by clip_id
        df = df.sort_values("clip_id").reset_index(drop=True)
        if ref_keys is None:
            ref_keys = df["clip_id"].tolist()
        elif df["clip_id"].tolist() != ref_keys:
            df = df.set_index("clip_id").loc[ref_keys].reset_index()

        ev = summarize_oof_evaluation(df, df["prob"].to_numpy())
        ma, mall, mcal, mv = ev["active_05"], ev["all_05"], ev["active_cal"], ev["video_active_05"]
        leaderboard.append({
            "model": name,
            "act_acc": round(ma["accuracy"], 4),
            "act_f1": round(ma["f1_macro"], 4),
            "act_auc": round(ma["roc_auc"], 4),
            "act_loss": round(ma["log_loss"], 4),
            "act_acc_cal": round(mcal["accuracy"], 4),
            "best_thr": round(mcal["threshold"], 3),
            "all_acc": round(mall["accuracy"], 4),
            "all_auc": round(mall["roc_auc"], 4),
            "vid_acc": round(mv["accuracy"], 4),
            "vid_auc": round(mv["roc_auc"], 4),
        })
        loaded.append((name, df, df["prob"].to_numpy(), te_p))

    if not loaded:
        print("No completed 5-fold models found.", flush=True)
        return

    # Fit nested out-of-fold logit blend weights (minimize Active LogLoss on other 4 folds!)
    ref_df = loaded[0][1]
    y_all = ref_df["label"].to_numpy(dtype=np.int64)
    folds = ref_df["fold"].to_numpy(dtype=np.int64)
    act_mask = (ref_df["sec_idx"] >= 7).to_numpy()

    oof_logits = np.stack([_logit(x[2]) for x in loaded], axis=1)  # (N, M)
    te_logits = np.stack([_logit(x[3]) for x in loaded], axis=1)   # (N_test, M)
    m_cnt = len(loaded)

    if m_cnt >= 2:
        ens_oof_probs = np.zeros(len(ref_df), dtype=np.float64)
        ens_te_logits = np.zeros(len(test_df), dtype=np.float64)
        fold_weights = []
        for f in range(5):
            fit_mask = (folds != f) & act_mask
            eval_mask = folds == f
            y_fit = y_all[fit_mask]
            X_fit = oof_logits[fit_mask]

            def loss_fn(w: np.ndarray) -> float:
                w_norm = np.exp(w) / np.sum(np.exp(w))
                p = np.clip(_sigmoid(X_fit @ w_norm), 1e-6, 1.0 - 1e-6)
                return float(-np.mean(y_fit * np.log(p) + (1 - y_fit) * np.log(1 - p)))

            res = minimize(loss_fn, np.zeros(m_cnt), method="BFGS")
            w_opt = np.exp(res.x) / np.sum(np.exp(res.x))
            fold_weights.append(w_opt)
            ens_oof_probs[eval_mask] = _sigmoid(oof_logits[eval_mask] @ w_opt)
            ens_te_logits += (te_logits @ w_opt) / 5.0

        mean_w = np.mean(fold_weights, axis=0)
        ens_te_probs = _sigmoid(ens_te_logits)
        print("\n=== Ensemble Blend Weights ===", flush=True)
        for (name, _, _, _), w in zip(loaded, mean_w):
            print(f"  {name:28s}: weight={w:.4f}", flush=True)

        ev_ens = summarize_oof_evaluation(ref_df, ens_oof_probs)
        ma, mall, mcal, mv = ev_ens["active_05"], ev_ens["all_05"], ev_ens["active_cal"], ev_ens["video_active_05"]
        leaderboard.append({
            "model": "exp4_nested_ensemble",
            "act_acc": round(ma["accuracy"], 4),
            "act_f1": round(ma["f1_macro"], 4),
            "act_auc": round(ma["roc_auc"], 4),
            "act_loss": round(ma["log_loss"], 4),
            "act_acc_cal": round(mcal["accuracy"], 4),
            "best_thr": round(mcal["threshold"], 3),
            "all_acc": round(mall["accuracy"], 4),
            "all_auc": round(mall["roc_auc"], 4),
            "vid_acc": round(mv["accuracy"], 4),
            "vid_auc": round(mv["roc_auc"], 4),
        })
        print(f"Ensemble ActBehaviors: {ev_ens['behavior_acc_active']} | Ang={ev_ens['angle_acc_active']}", flush=True)
        ev_ens["val_df"].to_csv("artifacts/results/exp4_ensemble_oof.csv", index=False)
        np.save("artifacts/results/exp4_ensemble_test_probs.npy", ens_te_probs)

        Path("submissions").mkdir(parents=True, exist_ok=True)
        sub_05 = pd.DataFrame({"id": test_df["id"], "label": (ens_te_probs >= 0.5).astype(int)})
        sub_05.to_csv("submissions/sub_final_ensemble.csv", index=False)
        sub_cal = pd.DataFrame({"id": test_df["id"], "label": (ens_te_probs >= mcal["threshold"]).astype(int)})
        sub_cal.to_csv("submissions/sub_final_ensemble_calibrated.csv", index=False)
        print(
            f"Saved submissions/sub_final_ensemble.csv (counts={sub_05['label'].value_counts().to_dict()}) "
            f"and sub_final_ensemble_calibrated.csv (thr={mcal['threshold']:.3f}, counts={sub_cal['label'].value_counts().to_dict()})",
            flush=True,
        )

    lb_df = pd.DataFrame(leaderboard)
    lb_df.to_csv("artifacts/results/final_leaderboard.csv", index=False)
    print("\n=== Final Experiment Leaderboard (5-Fold Subject CV) ===", flush=True)
    print(lb_df.to_string(index=False), flush=True)

    # Verify all generated submission files
    sample_sub = pd.read_csv(Path.home() / ".cache/kagglehub/competitions/data-slayer-4/sample_submission.csv")
    print("\n=== Submission Verification ===", flush=True)
    for sp in sorted(Path("submissions").glob("*.csv")):
        s = pd.read_csv(sp)
        ok = (
            list(s.columns) == list(sample_sub.columns)
            and len(s) == len(sample_sub)
            and (s["id"].values == sample_sub["id"].values).all()
            and set(s["label"].unique()).issubset({0, 1})
            and not s.isna().any().any()
        )
        print(f"  {sp.name:42s}: valid={ok}, rows={len(s)}, counts={s['label'].value_counts().to_dict()}", flush=True)


if __name__ == "__main__":
    main()
