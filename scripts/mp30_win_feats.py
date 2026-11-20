"""Strictly per-window 30 fps kinematic features from isolated MediaPipe (mp30_clean).

Compliance guarantees:
  - Processes every 1-second (30-frame) window completely independently.
  - Zero cross-window normalization, smoothing, or chain state.
  - Resolution-independent aspect-ratio scaling (16:9 normalized coords, never inspects pixel dims).

Input:  arr of shape (N, 30, 220) from scripts/50_mp30_compliant.py
        (0..131 = 33 pose landmarks x [x, y, z, vis]; 132..219 = 2 hands x [det, is_right, 21*(x, y)])
Output: sig of shape (N, 30, 28) float32 — clean, NaN-free within-window kinematic signals.
"""
from __future__ import annotations

import numpy as np

ASPECT_X = 16.0 / 9.0
F_POSE = 33 * 4
F_HAND = 2 + 42


def _pose_xyv(pz: np.ndarray, idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = pz[:, :, idx, 0] * ASPECT_X
    y = pz[:, :, idx, 1]
    v = pz[:, :, idx, 3]
    return x, y, v


def _hand_xy(hp: np.ndarray, k: int, idx: int) -> tuple[np.ndarray, np.ndarray]:
    x = hp[:, :, k, 2 + 2 * idx] * ASPECT_X
    y = hp[:, :, k, 3 + 2 * idx]
    return x, y


def _frame_vel(x: np.ndarray, y: np.ndarray, ok: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Strictly within-window 30 fps speed (frame t - frame t-1, 0 at t=0 or invalid)."""
    dx = np.zeros_like(x)
    dy = np.zeros_like(y)
    dx[:, 1:] = x[:, 1:] - x[:, :-1]
    dy[:, 1:] = y[:, 1:] - y[:, :-1]
    both_ok = np.zeros_like(ok, dtype=bool)
    both_ok[:, 1:] = ok[:, 1:] & ok[:, :-1]
    v = np.where(both_ok, np.hypot(dx, dy) / scale, 0.0)
    return np.clip(v, 0.0, 2.0)


def compute_mp30_window_signals(arr: np.ndarray) -> np.ndarray:
    """Vectorized strictly single-window kinematic feature extractor: (N, 30, 220) -> (N, 30, 28)."""
    x = np.asarray(arr, dtype=np.float32)
    n, t, f = x.shape
    assert f == F_POSE + 2 * F_HAND, f"Unexpected mp30 feature dim {f}"

    pz = x[:, :, :F_POSE].reshape(n, t, 33, 4)
    hp = x[:, :, F_POSE:].reshape(n, t, 2, F_HAND)

    nx, ny, nv = _pose_xyv(pz, 0)
    nz = pz[:, :, 0, 2]
    ok_n = nv > 0.5

    # Face center from visible ears/eyes (7, 8, 2, 5)
    cx_num = np.zeros((n, t), dtype=np.float32)
    cy_num = np.zeros((n, t), dtype=np.float32)
    c_cnt = np.zeros((n, t), dtype=np.float32)
    for j in (7, 8, 2, 5):
        px, py, pv = _pose_xyv(pz, j)
        m = (pv > 0.5).astype(np.float32)
        cx_num += px * m
        cy_num += py * m
        c_cnt += m
    ok_h = ok_n & (c_cnt > 0)
    cx = cx_num / np.maximum(1.0, c_cnt)
    cy = cy_num / np.maximum(1.0, c_cnt)

    # Shoulders & elbows & wrists
    lsx, lsy, lsv = _pose_xyv(pz, 11)
    rsx, rsy, rsv = _pose_xyv(pz, 12)
    lex, ley, lev = _pose_xyv(pz, 13)
    rex, rey, rev = _pose_xyv(pz, 14)
    lwx, lwy, lwv = _pose_xyv(pz, 15)
    rwx, rwy, rwv = _pose_xyv(pz, 16)

    ok_s = (lsv > 0.5) & (rsv > 0.5)
    smx = 0.5 * (lsx + rsx)
    smy = 0.5 * (lsy + rsy)

    # Strictly per-window body scale (median over valid frames inside THIS 1-s window only)
    sw = np.hypot(lsx - rsx, lsy - rsy)
    th = np.hypot(nx - smx, ny - smy)
    sc_frame = np.maximum(sw, th)
    ok_sc = ok_s & ok_n & (sc_frame > 0.03)
    scale_win = np.full(n, 0.25, dtype=np.float32)
    for i in range(n):
        valid = sc_frame[i][ok_sc[i]]
        if len(valid) >= 3:
            scale_win[i] = float(np.median(valid))
        elif ok_s[i].sum() >= 3:
            v2 = sw[i][ok_s[i]]
            if len(v2) > 0 and float(np.median(v2)) > 0.03:
                scale_win[i] = float(np.median(v2))
    scale = np.clip(scale_win, 0.05, 2.0)[:, None]  # (N, 1)

    # Instantaneous head yaw/pitch proxy and within-window excursion
    hx = np.where(ok_h, np.clip((nx - cx) / scale, -2.5, 2.5), 0.0)
    hy = np.where(ok_h, np.clip((ny - cy) / scale, -2.5, 2.5), 0.0)
    hmag = np.hypot(hx, hy)

    hx_med = np.zeros((n, 1), dtype=np.float32)
    hy_med = np.zeros((n, 1), dtype=np.float32)
    for i in range(n):
        if ok_h[i].any():
            hx_med[i, 0] = float(np.median(hx[i][ok_h[i]]))
            hy_med[i, 0] = float(np.median(hy[i][ok_h[i]]))
    hx_rel = np.where(ok_h, np.clip(hx - hx_med, -2.0, 2.0), 0.0)
    hy_rel = np.where(ok_h, np.clip(hy - hy_med, -2.0, 2.0), 0.0)

    dhx = np.zeros_like(hx)
    dhy = np.zeros_like(hy)
    dhx[:, 1:] = hx[:, 1:] - hx[:, :-1]
    dhy[:, 1:] = hy[:, 1:] - hy[:, :-1]
    both_h = np.zeros_like(ok_h)
    both_h[:, 1:] = ok_h[:, 1:] & ok_h[:, :-1]
    head_vel = np.where(both_h, np.clip(np.hypot(dhx, dhy), 0.0, 2.0), 0.0)

    # Nose relative to shoulder midpoint & shoulder tilt
    nose_sm_y = np.where(ok_n & ok_s, np.clip((ny - smy) / scale, -2.5, 2.5), 0.0)
    nose_sm_x = np.where(ok_n & ok_s, np.clip((nx - smx) / scale, -2.5, 2.5), 0.0)
    sh_tilt = np.where(ok_s, np.clip((lsy - rsy) / scale, -1.5, 1.5), 0.0)

    # Pose fingertip-to-other-wrist distances (watch check / interaction)
    def min_fing_dist(js: tuple[int, ...], wx: np.ndarray, wy: np.ndarray, wv: np.ndarray) -> np.ndarray:
        best = np.full((n, t), 3.0, dtype=np.float32)
        ok_w = wv > 0.5
        for j in js:
            fx, fy, fv = _pose_xyv(pz, j)
            d = np.hypot(fx - wx, fy - wy) / scale
            best = np.where((fv > 0.5) & ok_w, np.minimum(best, d), best)
        return np.clip(best, 0.0, 3.0)

    lf_rw = min_fing_dist((19, 21, 17), rwx, rwy, rwv)
    rf_lw = min_fing_dist((20, 22, 18), lwx, lwy, lwv)

    # Hand-landmarker cross-hand tip-to-wrist distances & hand spreads
    h0_det = hp[:, :, 0, 0] > 0.5
    h1_det = hp[:, :, 1, 0] > 0.5
    both_hands = h0_det & h1_det
    any_hand = h0_det | h1_det

    h0_wx, h0_wy = _hand_xy(hp, 0, 0)
    h1_wx, h1_wy = _hand_xy(hp, 1, 0)
    h0_ix, h0_iy = _hand_xy(hp, 0, 8)
    h1_ix, h1_iy = _hand_xy(hp, 1, 8)
    d01 = np.hypot(h0_ix - h1_wx, h0_iy - h1_wy) / scale
    d10 = np.hypot(h1_ix - h0_wx, h1_iy - h0_wy) / scale
    hand_idx_ow = np.where(both_hands, np.clip(np.minimum(d01, d10), 0.0, 3.0), 3.0)

    hand_tip_ow = np.full((n, t), 3.0, dtype=np.float32)
    for tip_id in (4, 8, 12):
        t0x, t0y = _hand_xy(hp, 0, tip_id)
        t1x, t1y = _hand_xy(hp, 1, tip_id)
        dt01 = np.hypot(t0x - h1_wx, t0y - h1_wy) / scale
        dt10 = np.hypot(t1x - h0_wx, t1y - h0_wy) / scale
        hand_tip_ow = np.where(both_hands, np.minimum(hand_tip_ow, np.minimum(dt01, dt10)), hand_tip_ow)
    hand_tip_ow = np.clip(hand_tip_ow, 0.0, 3.0)

    def hand_spread(k: int, det: np.ndarray, wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
        acc = np.zeros((n, t), dtype=np.float32)
        for tip_id in (4, 8, 12, 16, 20):
            tx, ty = _hand_xy(hp, k, tip_id)
            acc += np.hypot(tx - wx, ty - wy) / scale
        return np.where(det, np.clip(acc / 5.0, 0.0, 2.0), 0.0)

    h0_sp = hand_spread(0, h0_det, h0_wx, h0_wy)
    h1_sp = hand_spread(1, h1_det, h1_wx, h1_wy)

    # Wrist / elbow kinematics
    ok_lw = lwv > 0.5
    ok_rw = rwv > 0.5
    w2w = np.where(ok_lw & ok_rw, np.clip(np.hypot(lwx - rwx, lwy - rwy) / scale, 0.0, 3.0), 3.0)
    lw_y = np.where(ok_lw & ok_s, np.clip((lwy - smy) / scale, -2.0, 2.5), 2.0)
    rw_y = np.where(ok_rw & ok_s, np.clip((rwy - smy) / scale, -2.0, 2.5), 2.0)
    lw_n = np.where(ok_lw & ok_n, np.clip(np.hypot(lwx - nx, lwy - ny) / scale, 0.0, 3.0), 3.0)
    rw_n = np.where(ok_rw & ok_n, np.clip(np.hypot(rwx - nx, rwy - ny) / scale, 0.0, 3.0), 3.0)
    lw_vel = _frame_vel(lwx, lwy, ok_lw, scale)
    rw_vel = _frame_vel(rwx, rwy, ok_rw, scale)
    le_y = np.where((lev > 0.5) & ok_s, np.clip((ley - smy) / scale, -2.0, 2.5), 2.0)
    re_y = np.where((rev > 0.5) & ok_s, np.clip((rey - smy) / scale, -2.0, 2.5), 2.0)

    out = np.stack([
        hx, hy, hmag, hx_rel, hy_rel, head_vel,
        nose_sm_y, nose_sm_x, sh_tilt,
        lf_rw, rf_lw, hand_idx_ow, hand_tip_ow,
        w2w, lw_y, rw_y, lw_n, rw_n, lw_vel, rw_vel,
        le_y, re_y,
        ok_n.astype(np.float32), both_hands.astype(np.float32), any_hand.astype(np.float32),
        h0_sp, h1_sp, np.clip(nz, -2.0, 2.0),
    ], axis=-1).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def extract_body_centered_mp30_coords(arr: np.ndarray) -> np.ndarray:
    """Compact upper-body pose coordinates centered on nose/shoulders: (N, 30, 220) -> (N, 30, 39).

    Uses upper-body landmarks (0 nose, 2/5 eyes, 7/8 ears, 11/12 shoulders, 13/14 elbows,
    15/16 wrists, 19/20 index) -> 13 joints x (dx, dy, vis) normalized per-window.
    """
    x = np.asarray(arr, dtype=np.float32)
    n, t, _ = x.shape
    pz = x[:, :, :F_POSE].reshape(n, t, 33, 4)
    lsx, lsy, lsv = _pose_xyv(pz, 11)
    rsx, rsy, rsv = _pose_xyv(pz, 12)
    nx, ny, nv = _pose_xyv(pz, 0)
    ok_s = (lsv > 0.5) & (rsv > 0.5)
    smx = 0.5 * (lsx + rsx)
    smy = 0.5 * (lsy + rsy)
    sw = np.hypot(lsx - rsx, lsy - rsy)
    th = np.hypot(nx - smx, ny - smy)
    sc_frame = np.maximum(sw, th)
    ok_sc = ok_s & (nv > 0.5) & (sc_frame > 0.03)
    scale_win = np.full(n, 0.25, dtype=np.float32)
    for i in range(n):
        valid = sc_frame[i][ok_sc[i]]
        if len(valid) >= 3:
            scale_win[i] = float(np.median(valid))
    scale = np.clip(scale_win, 0.05, 2.0)[:, None]

    joints = (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 19, 20)
    parts = []
    for j in joints:
        jx, jy, jv = _pose_xyv(pz, j)
        ok = (jv > 0.5) & ok_s
        dx = np.where(ok, np.clip((jx - smx) / scale, -3.0, 3.0), 0.0)
        dy = np.where(ok, np.clip((jy - smy) / scale, -3.0, 3.0), 0.0)
        parts.extend([dx, dy, np.clip(jv, 0.0, 1.0)])
    return np.nan_to_num(np.stack(parts, axis=-1).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
