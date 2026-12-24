"""Prepare leak-free 37-run 0.9031 teacher 9-class targets and per-clip isolated edge kinematic features.

Outputs:
  - edge_distill/artifacts/teacher_9class_targets.npz  (~350 KB, git-tracked for reproducibility)
  - edge_distill/work/edge_features_30f.npz          (local cache of 5 nested edge feature tiers)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
EDGE_DIR = Path(__file__).resolve().parent
ART_DIR = EDGE_DIR / "artifacts"
WORK_DIR = EDGE_DIR / "work"
ART_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR.mkdir(parents=True, exist_ok=True)

ASPECT_X = 16.0 / 9.0
F_POSE_MP = 33 * 4
F_HAND_MP = 2 + 42

# Exact 37-run 0.9031 Public LB teacher ensemble (6 families)
TEACHER_FAM = {
    "vitl_k8_man": [
        "vitl30_person_k8_mean_manual",
        "vitl30_person_k8_mean_manual_seed2",
        "vitl30_person_k8_mean_manual_seed66",
        "vitl30_person_k8_mean_manual_seed77",
        "vith30_person_k8_mean_manual",
    ],
    "vitl_k8_b7": [
        "vitl30_person_k8_mean_b7",
        "vitl30_person_k8_mean_b7_seed33",
        "vitl30_person_k8_mean_b7_seed44",
    ],
    "vitl_k4_tcn": [
        "vitl30_person_k4_tcn_manual",
        "vitl30_person_k4_tcn_b7",
        "vitl30_person_k4_tcn_manual_seed22",
    ],
    "vitl_hands": [
        "vitl30_hands_k4_mean_manual",
        "vitl30_hands_k4_mean_b7",
        "vitl30_hands_k8_mean_manual",
    ],
    "probe_joint": [
        "probe30_vitg384_joint_s4",
        "probe30_vitg384_joint_b7",
        "probe30_vitg384_joint_manual",
    ],
    "mm_tcn_gru": [
        f"mm30_{a}_{b}_seed{s}"
        for a in ("tcn", "gru")
        for b in ("b7", "manual")
        for s in range(11, 16)
    ],
}
TEACHER_W = {
    "vitl_k8_man": 0.35,
    "vitl_k8_b7": 0.18,
    "vitl_k4_tcn": 0.12,
    "vitl_hands": 0.15,
    "probe_joint": 0.15,
    "mm_tcn_gru": 0.05,
}


def align_ids(arr: np.ndarray, ids: np.ndarray, target: np.ndarray) -> np.ndarray:
    ids_s = ids.astype(str)
    if len(ids_s) == len(target) and (ids_s == target).all():
        return arr.astype(np.float32)
    idx = pd.Series(np.arange(len(ids_s)), index=ids_s).loc[target].to_numpy()
    return arr[idx].astype(np.float32)


def nested_prior_eval(score: np.ndarray, y_rule: np.ndarray, y_man: np.ndarray, folds: np.ndarray) -> dict[str, float]:
    pred = np.zeros(len(score), dtype=int)
    for f in np.unique(folds):
        tr, va = folds != f, folds == f
        tau_f = float(np.quantile(score[tr], 1.0 - float(y_rule[tr].mean())))
        pred[va] = (score[va] >= tau_f).astype(int)
    return {
        "rule_F1": float(f1_score(y_rule, pred, average="macro")),
        "vis_F1": float(f1_score(y_man, pred, average="macro")),
        "rule_AUC": float(roc_auc_score(y_rule, score)),
        "vis_AUC": float(roc_auc_score(y_man, score)),
    }


def extract_edge_modalities(arr: np.ndarray) -> dict[str, np.ndarray]:
    """Strictly per-clip isolated 30 FPS feature extractor from mp30_clean (N, 30, 220).

    Produces 5 nested edge-deployable modalities:
      - pose_min12:        12 channels (minimal head + wrist kinematics; works with MoveNet/9-kp)
      - pose_only26:       26 channels (MediaPipe Pose ONLY; ZERO Hands detector)
      - pose_only_rich48:  48 channels (pose_only26 + 22 normalized upper-body coords; ZERO Hands)
      - pose_hands28:      28 channels (exact mp30_window_signals from clean_pipeline/05)
      - pose_hands_rich56: 56 channels (pose_only_rich48 + 8 MediaPipe Hands signals)
    """
    x = np.asarray(arr, dtype=np.float32)
    n, t, _ = x.shape
    pz = x[:, :, :F_POSE_MP].reshape(n, t, 33, 4)
    hp = x[:, :, F_POSE_MP:].reshape(n, t, 2, F_HAND_MP)

    def pxyv(idx: int):
        return pz[:, :, idx, 0] * ASPECT_X, pz[:, :, idx, 1], pz[:, :, idx, 3]

    def hxy(k: int, idx: int):
        return hp[:, :, k, 2 + 2 * idx] * ASPECT_X, hp[:, :, k, 3 + 2 * idx]

    nx, ny, nv = pxyv(0)
    nz = pz[:, :, 0, 2]
    ok_n = nv > 0.5

    # Face center from ears (7, 8) and eyes (2, 5)
    ex_l, ey_l, ev_l = pxyv(2)
    ex_r, ey_r, ev_r = pxyv(5)
    ar_lx, ar_ly, ar_lv = pxyv(7)
    ar_rx, ar_ry, ar_rv = pxyv(8)

    cx_n = np.zeros((n, t), dtype=np.float32)
    cy_n = np.zeros((n, t), dtype=np.float32)
    cc = np.zeros((n, t), dtype=np.float32)
    for px, py, pv in ((ar_lx, ar_ly, ar_lv), (ar_rx, ar_ry, ar_rv), (ex_l, ey_l, ev_l), (ex_r, ey_r, ev_r)):
        m = (pv > 0.5).astype(np.float32)
        cx_n += px * m
        cy_n += py * m
        cc += m
    ok_h = ok_n & (cc > 0)
    cx = cx_n / np.maximum(1.0, cc)
    cy = cy_n / np.maximum(1.0, cc)

    lsx, lsy, lsv = pxyv(11)
    rsx, rsy, rsv = pxyv(12)
    lex, ley, lev = pxyv(13)
    rex, rey, rev = pxyv(14)
    lwx, lwy, lwv = pxyv(15)
    rwx, rwy, rwv = pxyv(16)
    lix, liy, liv = pxyv(19)
    rix, riy, riv = pxyv(20)

    ok_s = (lsv > 0.5) & (rsv > 0.5)
    smx, smy = 0.5 * (lsx + rsx), 0.5 * (lsy + rsy)
    sw = np.hypot(lsx - rsx, lsy - rsy)
    th = np.hypot(nx - smx, ny - smy)
    sc_f = np.maximum(sw, th)
    ok_sc = ok_s & ok_n & (sc_f > 0.03)
    scale_w = np.full(n, 0.25, dtype=np.float32)
    for i in range(n):
        v = sc_f[i][ok_sc[i]]
        if len(v) >= 3:
            scale_w[i] = float(np.median(v))
    scale = np.clip(scale_w, 0.05, 2.0)[:, None]

    # Head pose & yaw cues (crucial for Repeated_Peeking & Looking_Around)
    hx = np.where(ok_h, np.clip((nx - cx) / scale, -2.5, 2.5), 0.0)
    hy = np.where(ok_h, np.clip((ny - cy) / scale, -2.5, 2.5), 0.0)
    hmag = np.hypot(hx, hy)
    hx_m = np.array([float(np.median(hx[i][ok_h[i]])) if ok_h[i].any() else 0.0 for i in range(n)], dtype=np.float32)[:, None]
    hy_m = np.array([float(np.median(hy[i][ok_h[i]])) if ok_h[i].any() else 0.0 for i in range(n)], dtype=np.float32)[:, None]
    hx_rel = np.where(ok_h, np.clip(hx - hx_m, -2.0, 2.0), 0.0)
    hy_rel = np.where(ok_h, np.clip(hy - hy_m, -2.0, 2.0), 0.0)

    ear_vis_asym = np.clip(ar_lv - ar_rv, -1.0, 1.0)
    eye_vis_asym = np.clip(ev_l - ev_r, -1.0, 1.0)
    ok_ears = ok_n & (ar_lv > 0.3) & (ar_rv > 0.3)
    ear_dist_asym = np.where(
        ok_ears,
        np.clip((np.hypot(nx - ar_lx, ny - ar_ly) - np.hypot(nx - ar_rx, ny - ar_ry)) / scale, -2.0, 2.0),
        0.0,
    )
    sw_th_ratio = np.where(ok_s & ok_n, np.clip(sw / np.maximum(th, 0.03), 0.0, 4.0), 1.0)

    def fvel(px, py, ok):
        dx = np.zeros_like(px)
        dy = np.zeros_like(py)
        dx[:, 1:] = px[:, 1:] - px[:, :-1]
        dy[:, 1:] = py[:, 1:] - py[:, :-1]
        bk = np.zeros_like(ok, dtype=bool)
        bk[:, 1:] = ok[:, 1:] & ok[:, :-1]
        return np.where(bk, np.clip(np.hypot(dx, dy) / scale, 0.0, 2.0), 0.0)

    hvel = np.zeros_like(hx)
    bk_h = np.zeros_like(ok_h)
    bk_h[:, 1:] = ok_h[:, 1:] & ok_h[:, :-1]
    hvel[:, 1:] = np.where(bk_h[:, 1:], np.clip(np.hypot(hx[:, 1:] - hx[:, :-1], hy[:, 1:] - hy[:, :-1]), 0.0, 2.0), 0.0)

    nose_smy = np.where(ok_n & ok_s, np.clip((ny - smy) / scale, -2.5, 2.5), 0.0)
    nose_smx = np.where(ok_n & ok_s, np.clip((nx - smx) / scale, -2.5, 2.5), 0.0)
    sh_tilt = np.where(ok_s, np.clip((lsy - rsy) / scale, -1.5, 1.5), 0.0)

    def mfing(js, wx, wy, wv):
        best = np.full((n, t), 3.0, dtype=np.float32)
        ow = wv > 0.5
        for j in js:
            fx, fy, fv = pxyv(j)
            best = np.where((fv > 0.5) & ow, np.minimum(best, np.hypot(fx - wx, fy - wy) / scale), best)
        return np.clip(best, 0.0, 3.0)

    lf_rw = mfing((19, 21, 17), rwx, rwy, rwv)
    rf_lw = mfing((20, 22, 18), lwx, lwy, lwv)

    ok_lw = lwv > 0.5
    ok_rw = rwv > 0.5
    w2w = np.where(ok_lw & ok_rw, np.clip(np.hypot(lwx - rwx, lwy - rwy) / scale, 0.0, 3.0), 3.0)
    lw_y = np.where(ok_lw & ok_s, np.clip((lwy - smy) / scale, -2.0, 2.5), 2.0)
    rw_y = np.where(ok_rw & ok_s, np.clip((rwy - smy) / scale, -2.0, 2.5), 2.0)
    lw_n = np.where(ok_lw & ok_n, np.clip(np.hypot(lwx - nx, lwy - ny) / scale, 0.0, 3.0), 3.0)
    rw_n = np.where(ok_rw & ok_n, np.clip(np.hypot(rwx - nx, rwy - ny) / scale, 0.0, 3.0), 3.0)
    lw_vel = fvel(lwx, lwy, ok_lw)
    rw_vel = fvel(rwx, rwy, ok_rw)
    le_y = np.where((lev > 0.5) & ok_s, np.clip((ley - smy) / scale, -2.0, 2.5), 2.0)
    re_y = np.where((rev > 0.5) & ok_s, np.clip((rey - smy) / scale, -2.0, 2.5), 2.0)
    nz_clip = np.clip(nz, -2.0, 2.0)

    # MediaPipe Hands features (only used by pose_hands28 and pose_hands_rich56)
    h0d = hp[:, :, 0, 0] > 0.5
    h1d = hp[:, :, 1, 0] > 0.5
    both_h = h0d & h1d
    any_h = h0d | h1d
    h0wx, h0wy = hxy(0, 0)
    h1wx, h1wy = hxy(1, 0)
    h0ix, h0iy = hxy(0, 8)
    h1ix, h1iy = hxy(1, 8)
    hi_ow = np.where(
        both_h,
        np.clip(np.minimum(np.hypot(h0ix - h1wx, h0iy - h1wy), np.hypot(h1ix - h0wx, h1iy - h0wy)) / scale, 0.0, 3.0),
        3.0,
    )
    ht_ow = np.full((n, t), 3.0, dtype=np.float32)
    for tid in (4, 8, 12):
        t0x, t0y = hxy(0, tid)
        t1x, t1y = hxy(1, tid)
        ht_ow = np.where(
            both_h,
            np.minimum(ht_ow, np.minimum(np.hypot(t0x - h1wx, t0y - h1wy), np.hypot(t1x - h0wx, t1y - h0wy)) / scale),
            ht_ow,
        )
    ht_ow = np.clip(ht_ow, 0.0, 3.0)

    def hspread(k, det, wx, wy):
        acc = np.zeros((n, t), dtype=np.float32)
        for tid in (4, 8, 12, 16, 20):
            tx, ty = hxy(k, tid)
            acc += np.hypot(tx - wx, ty - wy) / scale
        return np.where(det, np.clip(acc / 5.0, 0.0, 2.0), 0.0)

    hsp0 = hspread(0, h0d, h0wx, h0wy)
    hsp1 = hspread(1, h1d, h1wx, h1wy)
    # Extra 2 hand cues: min detected-hand distance to nose & highest hand relative to shoulders
    hn_d = np.full((n, t), 3.0, dtype=np.float32)
    hn_d = np.where(h0d & ok_n, np.minimum(hn_d, np.hypot(h0wx - nx, h0wy - ny) / scale), hn_d)
    hn_d = np.where(h1d & ok_n, np.minimum(hn_d, np.hypot(h1wx - nx, h1wy - ny) / scale), hn_d)
    hn_d = np.clip(hn_d, 0.0, 3.0)
    hy_s = np.full((n, t), 2.0, dtype=np.float32)
    hy_s = np.where(h0d & ok_s, np.minimum(hy_s, (h0wy - smy) / scale), hy_s)
    hy_s = np.where(h1d & ok_s, np.minimum(hy_s, (h1wy - smy) / scale), hy_s)
    hy_s = np.clip(hy_s, -2.0, 2.5)

    # 1) pose_min12 (12 channels: ultra-minimal head+wrists for MoveNet/9-kp)
    pose_min12 = np.stack([
        hx, hy, hx_rel, hy_rel, hvel, nose_smy,
        ear_dist_asym, w2w, lw_y, rw_y, lw_n, rw_n,
    ], axis=-1).astype(np.float32)

    # 2) pose_only26 (26 channels: MediaPipe Pose ONLY — ZERO Hands detector!)
    pose_only26 = np.stack([
        hx, hy, hmag, hx_rel, hy_rel, hvel, nose_smy, nose_smx, sh_tilt,
        ear_vis_asym, eye_vis_asym, ear_dist_asym, sw_th_ratio,
        lf_rw, rf_lw, w2w, lw_y, rw_y, lw_n, rw_n, lw_vel, rw_vel,
        le_y, re_y, ok_n.astype(np.float32), nz_clip,
    ], axis=-1).astype(np.float32)

    # 3) Normalized upper-body relative skeleton coords (22 channels: 11 landmarks x (dx, dy) wrt shoulder midpoint)
    #    Uses strictly MediaPipe Pose landmarks: nose(0), earL(7), earR(8), shL(11), shR(12),
    #    elbL(13), elbR(14), wrL(15), wrR(16), idxL(19), idxR(20)
    rel_coords = []
    for j in (0, 7, 8, 11, 12, 13, 14, 15, 16, 19, 20):
        jx, jy, jv = pxyv(j)
        ok_j = (jv > 0.35) & ok_s
        rel_coords.append(np.where(ok_j, np.clip((jx - smx) / scale, -2.5, 2.5), 0.0))
        rel_coords.append(np.where(ok_j, np.clip((jy - smy) / scale, -2.5, 2.5), 0.0))
    rel_22 = np.stack(rel_coords, axis=-1).astype(np.float32)
    pose_only_rich48 = np.concatenate([pose_only26, rel_22], axis=-1).astype(np.float32)

    # 4) pose_hands28 (exact mp30_window_signals from clean_pipeline/05)
    pose_hands28 = np.stack([
        hx, hy, hmag, hx_rel, hy_rel, hvel, nose_smy, nose_smx, sh_tilt,
        lf_rw, rf_lw, hi_ow, ht_ow,
        w2w, lw_y, rw_y, lw_n, rw_n, lw_vel, rw_vel, le_y, re_y,
        ok_n.astype(np.float32), both_h.astype(np.float32), any_h.astype(np.float32),
        hsp0, hsp1, nz_clip,
    ], axis=-1).astype(np.float32)

    # 5) pose_hands_rich56 (pose_only_rich48 + 8 hands channels)
    hands_8 = np.stack([
        hi_ow, ht_ow, both_h.astype(np.float32), any_h.astype(np.float32),
        hsp0, hsp1, hn_d, hy_s,
    ], axis=-1).astype(np.float32)
    pose_hands_rich56 = np.concatenate([pose_only_rich48, hands_8], axis=-1).astype(np.float32)

    out = {
        "pose_min12": pose_min12,
        "pose_only26": pose_only26,
        "pose_only_rich48": pose_only_rich48,
        "pose_hands28": pose_hands28,
        "pose_hands_rich56": pose_hands_rich56,
    }
    return {k: np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0) for k, v in out.items()}


def main():
    t0 = time.time()
    w = pd.read_csv(ROOT / "campaign_data/windows.csv")
    cids = w["clip_id"].astype(str).to_numpy()
    y_rule = w["target_h2"].to_numpy(np.int64)
    folds = w["fold"].to_numpy(np.int64)
    label_vid = w["label"].to_numpy(np.int64)
    beh_id = w["behavior_id"].to_numpy(np.int64)
    sec_idx = w["sec_idx"].to_numpy(np.int64)
    video_ids = w["video_id"].astype(str).to_numpy()
    behaviors = w["behavior"].astype(str).to_numpy()

    # Build manual visibility labels (exact match to labelling/labels/manual_windows.csv)
    mw = pd.read_csv(ROOT / "labelling/labels/manual_windows.csv")
    def _vid_to_clip(row):
        parts = row["vid"].split("/")
        snum = int(parts[1][1:])
        return f"{parts[0]}_subject_{snum}_{parts[2]}__c{int(row['sec']):02d}"
    mw["clip_id"] = mw.apply(_vid_to_clip, axis=1)
    m_map = mw.set_index("clip_id")["vis"].to_dict()
    y_man = np.array([1 if (l == 1 and m_map.get(c, 0.0) >= 0.5) else 0 for l, c in zip(label_vid, cids)], dtype=np.int64)
    beh9_rule = np.where(label_vid == 0, beh_id, np.where(sec_idx >= 7, beh_id, 8)).astype(np.int64)
    beh9_man = np.where(label_vid == 0, beh_id, np.where(y_man == 1, beh_id, 8)).astype(np.int64)

    # Load test IDs from official final submission
    sub_ref = pd.read_csv(ROOT / "final_submission/submission_final.csv")
    te_ids = sub_ref["id"].astype(str).to_numpy()
    sub_ref_label = sub_ref["label"].to_numpy(np.int64)

    # Reconstruct exact 37-run 0.9031 teacher OOF & test 9-class probabilities
    def _load9(run: str):
        for root_dir in (ROOT / "clean_runs", ROOT / "colab_clean_results"):
            p = root_dir / run / "oof_probs9.npz"
            if p.exists():
                z = np.load(p, allow_pickle=True)
                zt = np.load(root_dir / run / "test_probs9.npz", allow_pickle=True)
                o = pd.DataFrame(z["probs9"], index=z["clip_id"].astype(str)).loc[cids].to_numpy(np.float32)
                t = pd.DataFrame(zt["probs9"], index=zt["id"].astype(str)).loc[te_ids].to_numpy(np.float32)
                return o, t
        raise FileNotFoundError(f"Missing teacher run: {run}")

    R = {r: _load9(r) for runs in TEACHER_FAM.values() for r in runs}
    F9 = {
        k: (np.mean([R[r][0] for r in v], axis=0), np.mean([R[r][1] for r in v], axis=0))
        for k, v in TEACHER_FAM.items()
    }
    teacher_p9_oof = sum(TEACHER_W[k] * F9[k][0] for k in F9).astype(np.float32)
    teacher_p9_test = sum(TEACHER_W[k] * F9[k][1] for k in F9).astype(np.float32)
    raw_o = teacher_p9_oof[:, 4:8].sum(1)
    raw_t = teacher_p9_test[:, 4:8].sum(1)

    # Nested 5-fold LGBM 9-class stacker (exact 0.9031 recipe)
    Xo = np.hstack([np.log(F9[k][0] + 1e-4) for k in F9])
    Xt = np.hstack([np.log(F9[k][1] + 1e-4) for k in F9])
    so = np.zeros(len(cids), dtype=np.float32)
    st = np.zeros(len(te_ids), dtype=np.float32)
    for f in np.unique(folds):
        tr, va = folds != f, folds == f
        mu, sd = Xo[tr].mean(0), Xo[tr].std(0) + 1e-6
        m = lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=40,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
            verbose=-1, random_state=42,
        )
        m.fit((Xo[tr] - mu) / sd, y_rule[tr])
        so[va] = m.predict_proba((Xo[va] - mu) / sd)[:, 1]
        st += m.predict_proba((Xt - mu) / sd)[:, 1] / 5.0

    teacher_final_oof = (0.7 * raw_o + 0.3 * so).astype(np.float32)
    teacher_final_test = (0.7 * raw_t + 0.3 * st).astype(np.float32)
    tau_teacher = float(np.quantile(teacher_final_oof, 1.0 - float(y_rule.mean())))
    pred_test_teacher = (teacher_final_test >= tau_teacher).astype(np.int64)
    agree_ref = float((pred_test_teacher == sub_ref_label).mean())

    m_raw = nested_prior_eval(raw_o, y_rule, y_man, folds)
    m_fin = nested_prior_eval(teacher_final_oof, y_rule, y_man, folds)
    print(f"[TEACHER RAW-9]   Rule F1={m_raw['rule_F1']:.4f} | Vis F1={m_raw['vis_F1']:.4f} | Rule AUC={m_raw['rule_AUC']:.4f} | Vis AUC={m_raw['vis_AUC']:.4f}")
    print(f"[TEACHER FINAL]   Rule F1={m_fin['rule_F1']:.4f} | Vis F1={m_fin['vis_F1']:.4f} | Rule AUC={m_fin['rule_AUC']:.4f} | Vis AUC={m_fin['vis_AUC']:.4f}")
    print(f"[TEACHER TEST]    tau={tau_teacher:.6f} | test_pos={int(pred_test_teacher.sum())} | agree_vs_0.9031_sub={agree_ref:.4f} ({int((pred_test_teacher!=sub_ref_label).sum())} diffs)")

    # Save compact git-trackable teacher targets (~350 KB!)
    np.savez_compressed(
        ART_DIR / "teacher_9class_targets.npz",
        clip_id=cids,
        test_id=te_ids,
        video_id=video_ids,
        behavior=behaviors,
        sec_idx=sec_idx,
        fold=folds,
        y_rule=y_rule,
        y_man=y_man,
        beh9_rule=beh9_rule,
        beh9_man=beh9_man,
        teacher_p9_oof=teacher_p9_oof.astype(np.float16),
        teacher_p9_test=teacher_p9_test.astype(np.float16),
        teacher_final_oof=teacher_final_oof.astype(np.float32),
        teacher_final_test=teacher_final_test.astype(np.float32),
        sub_ref_label=sub_ref_label,
    )
    print(f"[SAVED] {ART_DIR / 'teacher_9class_targets.npz'} ({(ART_DIR / 'teacher_9class_targets.npz').stat().st_size / 1024:.1f} KB)")

    # Extract 5 nested per-clip isolated edge modalities from mp30_clean
    z_tr = np.load(ROOT / "stage_l40/pose/mp30_clean_train.npz", allow_pickle=True)
    z_te = np.load(ROOT / "stage_l40/pose/mp30_clean_test.npz", allow_pickle=True)
    raw_tr = align_ids(z_tr["feat"], z_tr["ids"], cids)
    raw_te = align_ids(z_te["feat"], z_te["ids"], te_ids)

    mods_tr = extract_edge_modalities(raw_tr)
    mods_te = extract_edge_modalities(raw_te)

    # Strict batch=1 per-clip isolation check (zero cross-clip leakage!)
    single_check = extract_edge_modalities(raw_te[7:8])
    for k in mods_te:
        diff = float(np.max(np.abs(single_check[k][0] - mods_te[k][7])))
        assert diff == 0.0, f"Per-clip isolation violated for {k}: max diff {diff}"
        print(f"  [MODALITY] {k:18s}: train={mods_tr[k].shape}, test={mods_te[k].shape}, batch1_diff={diff:.1f}")

    # Save local float16 feature cache
    cache_dict = {"clip_id": cids, "test_id": te_ids}
    for k in mods_tr:
        cache_dict[f"tr_{k}"] = mods_tr[k].astype(np.float16)
        cache_dict[f"te_{k}"] = mods_te[k].astype(np.float16)
    np.savez_compressed(WORK_DIR / "edge_features_30f.npz", **cache_dict)
    print(f"[SAVED] {WORK_DIR / 'edge_features_30f.npz'} ({(WORK_DIR / 'edge_features_30f.npz').stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.1f}s")

    # Save teacher reference metrics JSON
    with open(ART_DIR / "teacher_reference.json", "w") as f:
        json.dump(
            {
                "teacher_n_runs": 37,
                "teacher_public_lb": 0.9031,
                "teacher_raw9_oof": m_raw,
                "teacher_final_oof": m_fin,
                "teacher_tau": tau_teacher,
                "teacher_test_pos": int(pred_test_teacher.sum()),
                "agree_vs_official_09031_sub": agree_ref,
                "n_train": int(len(cids)),
                "n_test": int(len(te_ids)),
                "n_folds": 5,
                "modalities": {k: int(mods_tr[k].shape[-1]) for k in mods_tr},
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
