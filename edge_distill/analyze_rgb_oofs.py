"""Analyze all completed 5-fold Tier-2 RGB OOF predictions on labkc-comm3.

Computes:
  1. Exact per-fold (5 folds) mean ± std Rule F1, Vis F1, Rule AUC, Vis AUC for every R* run
  2. Exact per-behavior (8 behaviors) error rates for Teacher vs Tier-2 champions (INT8 & INT4)
  3. Compact Edge Multi-Model Ensembles (e.g., 11 MB S3D+Atto INT8, 20 MB INT4 trio, 38 MB INT8 trio)
  4. Deployment-only causal streaming smoothing (3s / 5s EMA on contiguous train videos, clearly separated from 1-s OOF)

Saves compact git-trackable JSON: /mnt/home/faris/projects/ds4-edge/rgb_results/rgb_oof_analysis.json
"""
from __future__ import annotations

import csv
import glob
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

EDGE_ROOT = Path("/mnt/home/faris/projects/ds4-edge")
DS4_CLEAN = Path("/mnt/home/faris/projects/ds4-clean")
OUT_DIR = EDGE_ROOT / "rgb_results"
sys.path.insert(0, str(EDGE_ROOT))
from run_rgb_distill_suite import macro_f1_np, nested_prior_eval_np, roc_auc_np


def per_behavior_errors(
    scores: np.ndarray,
    y_rule: np.ndarray,
    y_man: np.ndarray,
    folds: np.ndarray,
    beh_names: np.ndarray,
) -> dict[str, dict[str, Any]]:
    pred = np.zeros(len(scores), dtype=np.int64)
    for f in range(5):
        tr, va = folds != f, folds == f
        tau = float(np.quantile(scores[tr], 1.0 - float(y_rule[tr].mean())))
        pred[va] = (scores[va] >= tau).astype(np.int64)
    out = {}
    for b in sorted(set(beh_names.tolist())):
        m = beh_names == b
        out[b] = {
            "n": int(m.sum()),
            "rule_err": round(float((pred[m] != y_rule[m]).mean()), 4),
            "vis_err": round(float((pred[m] != y_man[m]).mean()), 4),
            "pred_pos_rate": round(float(pred[m].mean()), 4),
        }
    return out


def per_fold_stats(
    scores: np.ndarray,
    y_rule: np.ndarray,
    y_man: np.ndarray,
    folds: np.ndarray,
) -> dict[str, Any]:
    rf1s, vf1s, vaucs = [], [], []
    for f in range(5):
        tr, va = folds != f, folds == f
        tau = float(np.quantile(scores[tr], 1.0 - float(y_rule[tr].mean())))
        p = (scores[va] >= tau).astype(np.int64)
        rf1s.append(macro_f1_np(y_rule[va], p))
        vf1s.append(macro_f1_np(y_man[va], p))
        vaucs.append(roc_auc_np(y_man[va], scores[va]))
    return {
        "fold_rule_F1": [round(x, 4) for x in rf1s],
        "fold_vis_F1": [round(x, 4) for x in vf1s],
        "fold_vis_AUC": [round(x, 4) for x in vaucs],
        "mean_rule_F1": round(float(np.mean(rf1s)), 4),
        "std_rule_F1": round(float(np.std(rf1s)), 4),
        "mean_vis_F1": round(float(np.mean(vf1s)), 4),
        "std_vis_F1": round(float(np.std(vf1s)), 4),
        "mean_vis_AUC": round(float(np.mean(vaucs)), 4),
        "std_vis_AUC": round(float(np.std(vaucs)), 4),
    }


def causal_stream_eval(
    scores: np.ndarray,
    video_ids: np.ndarray,
    sec_idxs: np.ndarray,
    y_rule: np.ndarray,
    y_man: np.ndarray,
    folds: np.ndarray,
    teacher_oof: np.ndarray,
    sub_ref: np.ndarray,
    window: int,
) -> dict[str, Any]:
    """Strictly causal trailing mean over past `window` seconds within same video (deployment-only)."""
    sm = scores.copy()
    by_vid: dict[str, list[tuple[int, int]]] = {}
    for i, (v, s) in enumerate(zip(video_ids, sec_idxs)):
        by_vid.setdefault(str(v), []).append((int(s), i))
    for v, items in by_vid.items():
        items.sort(key=lambda t: t[0])
        idxs = [t[1] for t in items]
        vals = scores[idxs]
        for k in range(len(idxs)):
            k0 = max(0, k - window + 1)
            sm[idxs[k]] = float(vals[k0 : k + 1].mean())
    dummy_te = np.zeros_like(sub_ref, dtype=np.float32)
    m = nested_prior_eval_np(sm, dummy_te, y_rule, y_man, folds, teacher_oof, sub_ref)
    return {
        "rule_F1": m["rule_F1"],
        "vis_F1": m["vis_F1"],
        "rule_AUC": m["rule_AUC"],
        "vis_AUC": m["vis_AUC"],
    }


def main():
    zt = np.load(EDGE_ROOT / "teacher_9class_targets.npz", allow_pickle=True)
    cids = zt["clip_id"].astype(str)
    yr = zt["y_rule"]
    ym = zt["y_man"]
    folds = zt["fold"]
    pt = zt["teacher_final_oof"].astype(np.float32)
    sr = zt["sub_ref_label"]

    # Load video_id, sec_idx, behavior name from windows.csv
    win_meta = {}
    with open(DS4_CLEAN / "labels/windows.csv", "r") as f:
        for row in csv.DictReader(f):
            win_meta[row["clip_id"]] = (row["video_id"], int(row["sec_idx"]), row["behavior"])
    vids = np.array([win_meta[c][0] for c in cids])
    secs = np.array([win_meta[c][1] for c in cids], dtype=np.int64)
    behs = np.array([win_meta[c][2] for c in cids])

    # Load all completed R* JSON + OOF NPZs
    meta_by_name = {}
    oof_by_name = {}
    for jp in sorted(OUT_DIR.glob("R*.json")):
        d = json.loads(jp.read_text())
        nm = d["name"]
        meta_by_name[nm] = d
        npzp = OUT_DIR / f"{nm}_oof.npz"
        if npzp.exists():
            oof_by_name[nm] = np.load(npzp)

    # 1. Per-fold stability for every model (INT8)
    fold_stability = {
        "Teacher_0.9031_37runs": per_fold_stats(pt, yr, ym, folds),
    }
    for nm, z in sorted(oof_by_name.items()):
        sc8 = z["oof_p9_int8"].astype(np.float32)[:, 4:8].sum(1)
        fold_stability[nm] = per_fold_stats(sc8, yr, ym, folds)

    # 2. Per-behavior error rates for Teacher + key Tier-2 champions
    beh_targets = [
        "R2_swin3d_t_10f_192",
        "R2_swin3d_t_8f_160",
        "R5_swin3d_t_8f_160_FULL",
        "R2_video_s3d_10f_192",
        "R5_cnxt_femto_8f_192_NO_TSM",
        "R2_convnext_femto_8f_192",
        "R5_cnxt_atto_8f_NO_TSM",
        "R1_cnxt_atto_KD_Hybrid9",
        "R5_cnxt_atto_8f_160_FULL",
        "R2_mbv4_small_8f_160",
        "R2_mbv3_small_050_8f_160",
    ]
    per_beh = {"Teacher_0.9031_37runs": per_behavior_errors(pt, yr, ym, folds, behs)}
    for nm in beh_targets:
        if nm in oof_by_name:
            sc8 = oof_by_name[nm]["oof_p9_int8"].astype(np.float32)[:, 4:8].sum(1)
            per_beh[nm] = per_behavior_errors(sc8, yr, ym, folds, behs)
            if nm in ("R2_swin3d_t_10f_192", "R5_cnxt_femto_8f_192_NO_TSM", "R5_cnxt_atto_8f_NO_TSM"):
                sc4 = oof_by_name[nm]["oof_p9_int4"].astype(np.float32)[:, 4:8].sum(1)
                per_beh[f"{nm}_INT4"] = per_behavior_errors(sc4, yr, ym, folds, behs)

    # 3. Compact Edge Multi-Model Ensembles (INT8 & INT4)
    def _eval_ens(label: str, members: list[tuple[str, float, str, str]], mb_key: str) -> dict[str, Any] | None:
        if not all(m[0] in oof_by_name for m in members):
            return None
        oof = np.zeros(len(yr), dtype=np.float32)
        te = np.zeros(len(sr), dtype=np.float32)
        tot_mb = 0.0
        tot_macs = 0.0
        for nm, w, ok, tk in members:
            z = oof_by_name[nm]
            oof += w * z[ok].astype(np.float32)[:, 4:8].sum(1)
            te += w * z[tk].astype(np.float32)[:, 4:8].sum(1)
            tot_mb += float(meta_by_name[nm][mb_key])
            tot_macs += float(meta_by_name[nm]["macs_M"])
        m = nested_prior_eval_np(oof, te, yr, ym, folds, pt, sr)
        return {
            "name": label,
            "members": [f"{nm}*{w:.2f}" for nm, w, _, _ in members],
            "precision": mb_key.replace("mb_", "").upper(),
            "total_mb": round(tot_mb, 2),
            "total_macs_M": round(tot_macs, 1),
            **m,
            "per_behavior": per_behavior_errors(oof, yr, ym, folds, behs),
        }

    ens_specs = [
        ("EdgeEns_FemtoNoTSM_AttoNoTSM_INT8",  [("R5_cnxt_femto_8f_192_NO_TSM", 0.55, "oof_p9_int8", "te_p9_int8"), ("R5_cnxt_atto_8f_NO_TSM", 0.45, "oof_p9_int8", "te_p9_int8")], "mb_int8"),
        ("EdgeEns_S3D_AttoNoTSM_INT8",         [("R2_video_s3d_10f_192", 0.55, "oof_p9_int8", "te_p9_int8"), ("R5_cnxt_atto_8f_NO_TSM", 0.45, "oof_p9_int8", "te_p9_int8")], "mb_int8"),
        ("EdgeEns_S3D_FemtoNoTSM_INT8",        [("R2_video_s3d_10f_192", 0.50, "oof_p9_int8", "te_p9_int8"), ("R5_cnxt_femto_8f_192_NO_TSM", 0.50, "oof_p9_int8", "te_p9_int8")], "mb_int8"),
        ("EdgeEns_Swin3D_FemtoNoTSM_INT4",     [("R2_swin3d_t_10f_192", 0.60, "oof_p9_int4", "te_p9_int4"), ("R5_cnxt_femto_8f_192_NO_TSM", 0.40, "oof_p9_int4", "te_p9_int4")], "mb_int4"),
        ("EdgeEns_Swin3D_S3D_INT8",            [("R2_swin3d_t_10f_192", 0.65, "oof_p9_int8", "te_p9_int8"), ("R2_video_s3d_10f_192", 0.35, "oof_p9_int8", "te_p9_int8")], "mb_int8"),
        ("EdgeEns_Swin3D_S3D_FemtoNoTSM_INT4", [("R2_swin3d_t_10f_192", 0.50, "oof_p9_int4", "te_p9_int4"), ("R2_video_s3d_10f_192", 0.25, "oof_p9_int4", "te_p9_int4"), ("R5_cnxt_femto_8f_192_NO_TSM", 0.25, "oof_p9_int4", "te_p9_int4")], "mb_int4"),
        ("EdgeEns_Swin3D_S3D_FemtoNoTSM_INT8", [("R2_swin3d_t_10f_192", 0.50, "oof_p9_int8", "te_p9_int8"), ("R2_video_s3d_10f_192", 0.25, "oof_p9_int8", "te_p9_int8"), ("R5_cnxt_femto_8f_192_NO_TSM", 0.25, "oof_p9_int8", "te_p9_int8")], "mb_int8"),
        ("EdgeEns_Swin3D_S3D_AttoNoTSM_INT8",  [("R2_swin3d_t_10f_192", 0.50, "oof_p9_int8", "te_p9_int8"), ("R2_video_s3d_10f_192", 0.30, "oof_p9_int8", "te_p9_int8"), ("R5_cnxt_atto_8f_NO_TSM", 0.20, "oof_p9_int8", "te_p9_int8")], "mb_int8"),
        ("EdgeEns_FullFrame_ZeroDet_INT8",     [("R5_swin3d_t_8f_160_FULL", 0.70, "oof_p9_int8", "te_p9_int8"), ("R5_cnxt_atto_8f_160_FULL", 0.30, "oof_p9_int8", "te_p9_int8")], "mb_int8"),
    ]
    ensembles = []
    for label, members, mbk in ens_specs:
        r = _eval_ens(label, members, mbk)
        if r is not None:
            ensembles.append(r)

    # 4. Deployment-only causal live-stream smoothing (1s, 3s, 5s)
    stream_eval = {}
    for nm in ["R2_swin3d_t_10f_192", "R2_video_s3d_10f_192", "R5_cnxt_femto_8f_192_NO_TSM", "R5_cnxt_atto_8f_NO_TSM", "R5_swin3d_t_8f_160_FULL"]:
        if nm in oof_by_name:
            sc8 = oof_by_name[nm]["oof_p9_int8"].astype(np.float32)[:, 4:8].sum(1)
            stream_eval[nm] = {
                f"causal_{w}s": causal_stream_eval(sc8, vids, secs, yr, ym, folds, pt, sr, w)
                for w in (1, 3, 5)
            }

    out = {
        "n_models_analyzed": len(oof_by_name),
        "fold_stability": fold_stability,
        "per_behavior_oof": per_beh,
        "edge_ensembles": ensembles,
        "causal_stream_deployment_only": stream_eval,
    }
    out_path = OUT_DIR / "rgb_oof_analysis.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[SAVED] {out_path} ({len(oof_by_name)} models, {len(ensembles)} edge ensembles)")
    for e in ensembles:
        print(f"  [ENS] {e['name']:36s} | {e['precision']:4s} {e['total_mb']:5.2f}MB | RuleF1={e['rule_F1']:.4f} VisF1={e['vis_F1']:.4f} VisAUC={e['vis_AUC']:.4f} Agree={e['test_agree_teacher']:.4f}")


if __name__ == "__main__":
    main()
