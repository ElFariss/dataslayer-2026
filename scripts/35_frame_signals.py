"""Per-frame 30 fps behaviour signals for the temporal model (extra within-second stream).

From the MediaPipe 30 fps pose/hands (scripts/33), per sequence (train video / test chain), relative to the person's own
intro (seconds < 7; test fragments: whole fragment): 12 signals per frame —
  0-2  head direction: x and y offset from the intro median (robust-sd units, smoothed) and their magnitude
  3-5  fingertip-to-other-wrist distance: pose left-fingers→right-wrist, right-fingers→left-wrist, hand-model index→wrist
  6-7  wrist height relative to the shoulders (left, right)
  8-9  wrist-to-nose distance (left, right)
  10   nose visible flag      11  both hands detected flag
Distances are in body-scale units, clipped to [0, 3] (missing → 3). Output signals/sig_{train,test}.npz: ids, feat (N, 30, 12).
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("gh", P / "scripts/34_glance_hand_features.py")
gh = importlib.util.module_from_spec(spec); spec.loader.exec_module(gh)
xy, interp, smooth, W_PX, H_PX, F_POSE = gh.xy, gh.interp, gh.smooth, gh.W_PX, gh.H_PX, gh.F_POSE


def signals(feat, sec):
    T = len(feat)
    Pz = feat[:, :F_POSE].astype(np.float32).reshape(T, 33, 4)
    S = np.zeros((T, 12), np.float32)
    nx, ny, nv = xy(Pz, 0)
    ok_n = nv > 0.5
    pts = [xy(Pz, j) for j in (7, 8, 2, 5)]
    nvis = sum((v > 0.5).astype(int) for _, _, v in pts)
    cx = sum(np.where(v > 0.5, x, 0) for x, _, v in pts) / np.maximum(1, nvis)
    cy = sum(np.where(v > 0.5, y, 0) for _, y, v in pts) / np.maximum(1, nvis)
    lsx, lsy, lsv = xy(Pz, 11); rsx, rsy, rsv = xy(Pz, 12)
    smx, smy = (lsx + rsx) / 2, (lsy + rsy) / 2
    ok_s = (lsv > 0.5) & (rsv > 0.5)
    sc_t = np.maximum(np.abs(lsx - rsx), np.hypot(nx - smx, ny - smy))
    scale = float(np.median(sc_t[ok_s & ok_n])) if (ok_s & ok_n).sum() > 10 else 100.0
    ok_h = ok_n & (nvis > 0)
    pre = sec < 7
    if ok_h.sum() >= 10:
        hx = smooth(interp((nx - cx) / scale, ok_h)); hy = smooth(interp((ny - cy) / scale, ok_h))
        ref = pre if (pre & ok_h).sum() > 20 else ok_h
        bx, by = np.median(hx[ref]), np.median(hy[ref])
        sx = max(1.4826 * np.median(np.abs(hx[ref] - bx)), 0.02); sy = max(1.4826 * np.median(np.abs(hy[ref] - by)), 0.02)
        S[:, 0] = np.clip((hx - bx) / sx, -15, 15); S[:, 1] = np.clip((hy - by) / sy, -15, 15)
        S[:, 2] = np.hypot(S[:, 0], S[:, 1])
    lwx, lwy, lwv = xy(Pz, 15); rwx, rwy, rwv = xy(Pz, 16)
    with np.errstate(all="ignore"):
        def fing(js, wx, wy, wv):
            return np.nanmin(np.stack([np.where((xy(Pz, j)[2] > 0.5) & (wv > 0.5),
                                                np.hypot(xy(Pz, j)[0] - wx, xy(Pz, j)[1] - wy) / scale, np.nan) for j in js]), 0)
        S[:, 3] = fing((19, 21, 17), rwx, rwy, rwv)
        S[:, 4] = fing((20, 22, 18), lwx, lwy, lwv)
        hp = feat[:, F_POSE:].astype(np.float32).reshape(T, 2, 44)
        both = (hp[:, 0, 0] > 0) & (hp[:, 1, 0] > 0)
        hx_ = lambda k, i: (hp[:, k, 2 + 2 * i] * W_PX, hp[:, k, 3 + 2 * i] * H_PX)
        d01 = np.hypot(hx_(0, 8)[0] - hx_(1, 0)[0], hx_(0, 8)[1] - hx_(1, 0)[1])
        d10 = np.hypot(hx_(1, 8)[0] - hx_(0, 0)[0], hx_(1, 8)[1] - hx_(0, 0)[1])
        S[:, 5] = np.where(both, np.minimum(d01, d10) / scale, np.nan)
        S[:, 6] = np.where(lwv > 0.5, (lwy - smy) / scale, np.nan)
        S[:, 7] = np.where(rwv > 0.5, (rwy - smy) / scale, np.nan)
        S[:, 8] = np.where((lwv > 0.5) & ok_n, np.hypot(lwx - nx, lwy - ny) / scale, np.nan)
        S[:, 9] = np.where((rwv > 0.5) & ok_n, np.hypot(rwx - nx, rwy - ny) / scale, np.nan)
    for k in (3, 4, 5, 8, 9):
        S[:, k] = np.clip(np.nan_to_num(S[:, k], nan=3.0), 0, 3)
    for k in (6, 7):
        S[:, k] = np.clip(np.nan_to_num(S[:, k], nan=2.0), -2, 2)
    S[:, 10] = ok_n; S[:, 11] = both
    return S


def main():
    out = P / "signals"; out.mkdir(exist_ok=True)
    w = pd.read_csv(P / "campaign_data/windows.csv")
    tr = np.load(P / "mp30/mp30_train.npz"); te = np.load(P / "mp30/mp30_test.npz")
    ti = pd.Series(np.arange(len(tr["ids"])), index=tr["ids"])
    Str = np.zeros((len(w), 30, 12), np.float32)
    pos = pd.Series(np.arange(len(w)), index=w.clip_id)
    for _, g in w.sort_values(["video_id", "sec_idx"]).groupby("video_id"):
        fr = tr["feat"][ti.loc[g.clip_id].to_numpy()].reshape(-1, 220)
        S = signals(fr, np.repeat(g.sec_idx.to_numpy(), 30)).reshape(len(g), 30, 12)
        Str[pos.loc[g.clip_id].to_numpy()] = S
    np.savez(out / "sig_train.npz", ids=w.clip_id.to_numpy().astype(str), feat=Str.astype(np.float16))
    ch = gh_chains()
    tei = pd.Series(np.arange(len(te["ids"])), index=te["ids"])
    te_ids = pd.read_csv(P / "stage_l40/test_ids.csv").iloc[:, 0].to_numpy()
    tpos = pd.Series(np.arange(len(te_ids)), index=te_ids)
    Ste = np.zeros((len(te_ids), 30, 12), np.float32)
    for _, g in ch.sort_values(["chain_id", "pos"]).groupby("chain_id"):
        fr = te["feat"][tei.loc[g.id].to_numpy()].reshape(-1, 220)
        sec = np.repeat(g.pos.to_numpy() if len(g) >= 12 else np.full(len(g), 99), 30)   # fragments: no intro → whole fragment
        Ste[tpos.loc[g.id].to_numpy()] = signals(fr, sec).reshape(len(g), 30, 12)
    np.savez(out / "sig_test.npz", ids=te_ids.astype(str), feat=Ste.astype(np.float16))
    print("train", Str.shape, "test", Ste.shape, "| head-dev |>3| frac train", float((Str[..., 2] > 3).mean()).__round__(3),
          "| contact<0.35 frac", float((Str[..., 3:6].min(-1) < 0.35).mean()).__round__(3))


def gh_chains():
    return pd.read_csv(P / "artifacts/test_clusters_full.csv")


if __name__ == "__main__":
    main()
