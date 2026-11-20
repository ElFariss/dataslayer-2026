"""Strictly compliant per-window kinematic GBDT (LightGBM binary + 9-class + CatBoost).

Uses ONLY single-window geometric features and within-window temporal statistics
(mean, std, min, max, range, end-start, max_abs_vel, mean_abs_vel, max_abs_acc) from:
  - SAM 3D Body (sam3d_{train,test}.npz, 8 frames x 201)
  - WiLoR 3D Hands + mp16 face (wilor360_{train,test}.npz, 16 frames x 179)
  - MediaPipe IMAGE-mode landmarks/gaze (mp_{train,test}.npz, 10 frames x 104)
Plus per-fold PCA (fit strictly on fold != f) on the raw 3D/2D joint coordinates.
Zero cross-window features, zero sec_idx, zero mp30/sig.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

P = Path(__file__).resolve().parent.parent


def macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.int64)
    out = []
    for c in (0, 1):
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        out.append(0.0 if tp == 0 else 2.0 * tp / (2 * tp + fp + fn))
    return float(0.5 * (out[0] + out[1]))


def nested_cv_f1(y: np.ndarray, p: np.ndarray, folds: np.ndarray) -> tuple[float, list[float], np.ndarray]:
    oof_pred = np.zeros(len(y), dtype=np.int64)
    thrs = []
    for f in sorted(np.unique(folds)):
        tr = folds != f
        va = folds == f
        lo, hi = float(np.percentile(p[tr], 5)), float(np.percentile(p[tr], 95))
        ts = np.linspace(max(0.02, lo), min(0.98, hi), 97)
        bt = float(ts[int(np.argmax([macro_f1(y[tr], (p[tr] >= t).astype(np.int64)) for t in ts]))])
        thrs.append(bt)
        oof_pred[va] = (p[va] >= bt).astype(np.int64)
    return macro_f1(y, oof_pred), thrs, oof_pred


def summarize_stream(arr: np.ndarray) -> np.ndarray:
    """Compute 9 strictly within-window temporal statistics for (N, T, C) -> (N, 9*C)."""
    x = arr.astype(np.float32)
    dx = np.diff(x, axis=1)
    d2x = np.diff(dx, axis=1) if x.shape[1] >= 3 else np.zeros_like(dx)
    feats = [
        x.mean(axis=1),
        x.std(axis=1),
        x.min(axis=1),
        x.max(axis=1),
        x.max(axis=1) - x.min(axis=1),
        x[:, -1, :] - x[:, 0, :],
        np.abs(dx).max(axis=1),
        np.abs(dx).mean(axis=1),
        np.abs(d2x).max(axis=1),
    ]
    return np.concatenate(feats, axis=1).astype(np.float32)


def align_npz(path: Path, target_ids: np.ndarray) -> np.ndarray:
    z = np.load(path)
    ids = z["ids"].astype(str)
    feat = z["feat"].astype(np.float32)
    if len(ids) == len(target_ids) and (ids == target_ids).all():
        return feat
    idx = pd.Series(np.arange(len(ids)), index=ids).loc[target_ids].to_numpy()
    return feat[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose-dir", default=str(P / "stage_l40/pose"))
    ap.add_argument("--mp-dir", default=str(P / "mp_feats"))
    ap.add_argument("--mp30-dir", default="")
    ap.add_argument("--windows", default=str(P / "campaign_data/windows.csv"))
    ap.add_argument("--test-ids", default=str(P / "stage_l40/test_ids.csv"))
    ap.add_argument("--use-mp30", type=int, default=0)
    ap.add_argument("--out", default=str(P / "compliant_results/gbdt_kinematic"))
    ap.add_argument("--name", default="gbdt_kinematic")
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pose_dir = Path(a.pose_dir)
    mp_dir = Path(a.mp_dir)

    w = pd.read_csv(a.windows)
    te_ids = pd.read_csv(a.test_ids).iloc[:, 0].astype(str).to_numpy()
    clip_ids = w.clip_id.astype(str).to_numpy()

    s3_tr = align_npz(pose_dir / "sam3d_train.npz", clip_ids)
    s3_te = align_npz(pose_dir / "sam3d_test.npz", te_ids)
    wl_tr = align_npz(pose_dir / "wilor360_train.npz", clip_ids)
    wl_te = align_npz(pose_dir / "wilor360_test.npz", te_ids)
    mp_tr = align_npz(mp_dir / "mp_train.npz", clip_ids)
    mp_te = align_npz(mp_dir / "mp_test.npz", te_ids)

    # Fold-invariant scalar channels (strictly within-window)
    stat_tr_list = [
        summarize_stream(s3_tr[:, :, :27]),
        summarize_stream(np.concatenate([wl_tr[:, :, :42], wl_tr[:, :, 174:179]], axis=-1)),
        summarize_stream(np.concatenate([mp_tr[:, :, :20], mp_tr[:, :, 88:104]], axis=-1)),
    ]
    stat_te_list = [
        summarize_stream(s3_te[:, :, :27]),
        summarize_stream(np.concatenate([wl_te[:, :, :42], wl_te[:, :, 174:179]], axis=-1)),
        summarize_stream(np.concatenate([mp_te[:, :, :20], mp_te[:, :, 88:104]], axis=-1)),
    ]

    coord_blocks = [
        ("s3_coord", s3_tr[:, :, 27:], s3_te[:, :, 27:], 16),
        ("wl_coord", wl_tr[:, :, 42:174], wl_te[:, :, 42:174], 16),
        ("mp_coord", mp_tr[:, :, 20:88], mp_te[:, :, 20:88], 12),
    ]

    if a.use_mp30:
        import sys
        sc_dir = str(Path(__file__).resolve().parent)
        if sc_dir not in sys.path:
            sys.path.insert(0, sc_dir)
        from mp30_win_feats import compute_mp30_window_signals, extract_body_centered_mp30_coords

        m30_dir = Path(a.mp30_dir) if a.mp30_dir else pose_dir
        raw_m30_tr = align_npz(m30_dir / "mp30_clean_train.npz", clip_ids)
        raw_m30_te = align_npz(m30_dir / "mp30_clean_test.npz", te_ids)
        sig_tr = compute_mp30_window_signals(raw_m30_tr)
        sig_te = compute_mp30_window_signals(raw_m30_te)
        # Strict per-window independence check
        single_chk = compute_mp30_window_signals(raw_m30_te[7:8])
        assert float(np.max(np.abs(single_chk - sig_te[7:8]))) == 0.0, "mp30 window independence failed!"
        stat_tr_list.append(summarize_stream(sig_tr))
        stat_te_list.append(summarize_stream(sig_te))
        coord_blocks.append((
            "mp30_coord",
            extract_body_centered_mp30_coords(raw_m30_tr),
            extract_body_centered_mp30_coords(raw_m30_te),
            12,
        ))

    x_stat_tr = np.concatenate(stat_tr_list, axis=1)
    x_stat_te = np.concatenate(stat_te_list, axis=1)

    y = w.target_h2.to_numpy().astype(np.int64)
    sec = w.sec_idx.to_numpy().astype(np.int64)
    beh = w.behavior_id.to_numpy().astype(np.int64)
    vlab = w.label.to_numpy().astype(np.int64)
    y_beh9 = np.where(vlab == 0, beh, np.where(sec >= 7, beh, 8)).astype(np.int64)
    folds = w.fold.to_numpy().astype(np.int64)

    oof_lgb_bin = np.zeros(len(w), dtype=np.float32)
    oof_lgb_beh = np.zeros(len(w), dtype=np.float32)
    oof_cat_bin = np.zeros(len(w), dtype=np.float32)
    te_lgb_bin = np.zeros(len(te_ids), dtype=np.float32)
    te_lgb_beh = np.zeros(len(te_ids), dtype=np.float32)
    te_cat_bin = np.zeros(len(te_ids), dtype=np.float32)

    for f in range(5):
        trm = folds != f
        vam = folds == f

        # Fit PCA strictly on training fold frames
        pca_tr_parts, pca_va_parts, pca_te_parts = [], [], []
        for _, c_tr, c_te, n_comp in coord_blocks:
            pca = PCA(n_components=n_comp, random_state=a.seed + f)
            flat_fit = c_tr[trm].reshape(-1, c_tr.shape[-1])
            # Subsample frames slightly if huge? 5165 * 16 = 82k rows x 132 dims fits in <0.5s!
            pca.fit(flat_fit)
            z_tr = pca.transform(c_tr[trm].reshape(-1, c_tr.shape[-1])).reshape(int(trm.sum()), c_tr.shape[1], n_comp)
            z_va = pca.transform(c_tr[vam].reshape(-1, c_tr.shape[-1])).reshape(int(vam.sum()), c_tr.shape[1], n_comp)
            z_te = pca.transform(c_te.reshape(-1, c_te.shape[-1])).reshape(len(te_ids), c_te.shape[1], n_comp)
            pca_tr_parts.append(summarize_stream(z_tr))
            pca_va_parts.append(summarize_stream(z_va))
            pca_te_parts.append(summarize_stream(z_te))

        x_tr = np.concatenate([x_stat_tr[trm]] + pca_tr_parts, axis=1)
        x_va = np.concatenate([x_stat_tr[vam]] + pca_va_parts, axis=1)
        x_te = np.concatenate([x_stat_te] + pca_te_parts, axis=1)

        # 1. LightGBM binary
        m_lgb = lgb.LGBMClassifier(
            n_estimators=700,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.4,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=a.seed + f,
            n_jobs=a.n_jobs,
            verbose=-1,
        )
        m_lgb.fit(x_tr, y[trm])
        oof_lgb_bin[vam] = m_lgb.predict_proba(x_va)[:, 1]
        te_lgb_bin += m_lgb.predict_proba(x_te)[:, 1] / 5.0

        # 2. LightGBM 9-class active behavior
        m_beh = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=9,
            n_estimators=550,
            learning_rate=0.035,
            num_leaves=23,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.4,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=a.seed + 100 + f,
            n_jobs=a.n_jobs,
            verbose=-1,
        )
        m_beh.fit(x_tr, y_beh9[trm])
        oof_lgb_beh[vam] = m_beh.predict_proba(x_va)[:, 4:8].sum(axis=1)
        te_lgb_beh += m_beh.predict_proba(x_te)[:, 4:8].sum(axis=1) / 5.0

        # 3. CatBoost binary
        m_cat = CatBoostClassifier(
            iterations=900,
            learning_rate=0.04,
            depth=6,
            l2_leaf_reg=8.0,
            random_seed=a.seed + 200 + f,
            thread_count=a.n_jobs,
            allow_writing_files=False,
            verbose=0,
        )
        m_cat.fit(x_tr, y[trm])
        oof_cat_bin[vam] = m_cat.predict_proba(x_va)[:, 1]
        te_cat_bin += m_cat.predict_proba(x_te)[:, 1] / 5.0

        print(f"[{a.name}] fold {f} done ({time.time() - t0:.1f}s) dim={x_tr.shape[1]}", flush=True)

    oof = (oof_lgb_bin + oof_lgb_beh + oof_cat_bin) / 3.0
    te_prob = (te_lgb_bin + te_lgb_beh + te_cat_bin) / 3.0

    f1_ens, thrs, pred_nested = nested_cv_f1(y, oof, folds)
    f1_lgb_b, _, _ = nested_cv_f1(y, oof_lgb_bin, folds)
    f1_lgb_m, _, _ = nested_cv_f1(y, oof_lgb_beh, folds)
    f1_cat_b, _, _ = nested_cv_f1(y, oof_cat_bin, folds)

    res = {
        "name": a.name,
        "use_mp30": bool(a.use_mp30),
        "f1_win_nested": f1_ens,
        "f1_win_05": macro_f1(y, (oof >= 0.5).astype(int)),
        "auc_win": float(roc_auc_score(y, oof)),
        "submodels": {
            "lgb_bin": {"f1_nested": f1_lgb_b, "auc": float(roc_auc_score(y, oof_lgb_bin))},
            "lgb_beh9": {"f1_nested": f1_lgb_m, "auc": float(roc_auc_score(y, oof_lgb_beh))},
            "cat_bin": {"f1_nested": f1_cat_b, "auc": float(roc_auc_score(y, oof_cat_bin))},
        },
        "thrs": [round(t, 4) for t in thrs],
        "seconds": round(time.time() - t0, 1),
    }
    pd.DataFrame({
        "clip_id": w.clip_id, "prob": oof,
        "prob_lgb_bin": oof_lgb_bin, "prob_lgb_beh9": oof_lgb_beh, "prob_cat_bin": oof_cat_bin,
    }).to_csv(out / "oof.csv", index=False)
    pd.DataFrame({
        "id": te_ids, "prob": te_prob,
        "prob_lgb_bin": te_lgb_bin, "prob_lgb_beh9": te_lgb_beh, "prob_cat_bin": te_cat_bin,
    }).to_csv(out / "test_probs.csv", index=False)
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({
        "name": a.name,
        "f1_win_nested": round(f1_ens, 4),
        "auc_win": round(res["auc_win"], 4),
        "lgb_bin": round(f1_lgb_b, 4),
        "lgb_beh9": round(f1_lgb_m, 4),
        "cat_bin": round(f1_cat_b, 4),
        "sec": res["seconds"],
    }), flush=True)


if __name__ == "__main__":
    main()
