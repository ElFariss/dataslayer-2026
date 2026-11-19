"""Per-frame hand-geometry features for the temporal model (scripts/24_seq2.py --feats ...,pose --pose NAME) from WiLoR
3D hands (scripts/41) + MediaPipe mp16 face/shoulders (scripts/38, same 16 frames).

Mostly rotation-invariant 3D quantities, so front and side cameras give comparable numbers:
  flags/conf, wrist 2D position, hand box size, log depth of each hand and their depth difference,
  fingertip(one hand) -> wrist(other hand) 3D distances (watch/phone contact), closest 3D joint pair across hands,
  wrist-wrist 3D vs 2D distance (separates real contact from side-view overlap), tip->own-wrist (hand openness),
  thumb-index pinch, root-relative MANO joints, global hand orientation, wrist -> nose 2D distance (face/peeking).
Distances are divided by the hand's palm length (wrist -> middle MCP), so they are scale free.
Standardised with train statistics, clipped to +-5. Output DATA/pose/NAME_{train,test}.npz: ids, feat (N, 16, F) float16.
Usage: 42_pose_feats.py SEQDATA WILOR_DIR NAME --tr-res 360|720 [--te-res 360]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SLOT = 118
TIPS = [4, 8, 12, 16, 20]


def hand(f, s):
    o = f[..., s * SLOT:(s + 1) * SLOT]
    return dict(p=o[..., 0], right=o[..., 1], conf=o[..., 2], bb=o[..., 3:7], kp=o[..., 7:70].reshape(*o.shape[:-1], 21, 3),
                t=o[..., 70:73], k2=o[..., 73:115].reshape(*o.shape[:-1], 21, 2), go=o[..., 115:118])


def feats(f, mp):
    """f: (N, 16, 236) WiLoR; mp: (N, 16, 220) mp16 -> (N, 16, F)."""
    L, R = hand(f, 0), hand(f, 1)
    eps = 1e-6
    out = []
    pal = {}
    J = {}
    for k, h in (("L", L), ("R", R)):
        J[k] = h["kp"] + h["t"][..., None, :]                                      # camera-space joints
        pal[k] = np.linalg.norm(h["kp"][..., 9, :] - h["kp"][..., 0, :], axis=-1) + eps
        bw, bh = h["bb"][..., 2] - h["bb"][..., 0], h["bb"][..., 3] - h["bb"][..., 1]
        out += [h["p"], h["conf"], h["right"], h["k2"][..., 0, 0], h["k2"][..., 0, 1], bw, bh,
                np.log(np.clip(h["t"][..., 2], 1e-2, None)) * h["p"]]
    both = L["p"] * R["p"]
    scale = (pal["L"] + pal["R"]) / 2
    out.append((np.log(np.clip(L["t"][..., 2], 1e-2, None)) - np.log(np.clip(R["t"][..., 2], 1e-2, None))) * both)
    for a, b in (("L", "R"), ("R", "L")):
        for t in TIPS:
            out.append(np.linalg.norm(J[a][..., t, :] - J[b][..., 0, :], axis=-1) / scale * both)
    dall = np.linalg.norm(J["L"][..., :, None, :] - J["R"][..., None, :, :], axis=-1).min((-1, -2))
    out.append(dall / scale * both)
    out.append(np.linalg.norm(J["L"][..., 0, :] - J["R"][..., 0, :], axis=-1) / scale * both)
    out.append(np.linalg.norm(L["k2"][..., 0, :] - R["k2"][..., 0, :], axis=-1) * both)
    for k, h in (("L", L), ("R", R)):
        for t in TIPS:
            out.append(np.linalg.norm(h["kp"][..., t, :] - h["kp"][..., 0, :], axis=-1) / pal[k] * h["p"])
        out.append(np.linalg.norm(h["kp"][..., 4, :] - h["kp"][..., 8, :], axis=-1) / pal[k] * h["p"])
    cols = np.stack(out, -1)
    rel = []
    for k, h in (("L", L), ("R", R)):
        rel.append(((h["kp"] - h["kp"][..., :1, :]) / pal[k][..., None, None] * h["p"][..., None, None]).reshape(*h["p"].shape, 63))
        rel.append(h["go"] * h["p"][..., None])
    # face / shoulders from MediaPipe (pose 33 x (x, y, z, vis))
    P = mp[..., :132].astype(np.float32).reshape(*mp.shape[:-1], 33, 4)
    nose, nv = P[..., 0, :2], (P[..., 0, 3] > 0.5).astype(np.float32)
    sw = np.linalg.norm(P[..., 11, :2] - P[..., 12, :2], axis=-1) + 1e-3
    face = [nv, nose[..., 0] * nv, nose[..., 1] * nv]
    for h in (L, R):
        face.append(np.linalg.norm(h["k2"][..., 8, :] - nose, axis=-1) / sw * h["p"] * nv)
    return np.concatenate([cols, np.concatenate(rel, -1), np.stack(face, -1)], -1).astype(np.float32)


RW, LW = 41, 62                                           # MHR70 wrists
RT = [21, 25, 29, 33, 37]; LT = [42, 46, 50, 54, 58]      # fingertips (thumb..pinky)
UPPER = list(range(0, 9)) + list(range(21, 70))           # head, shoulders, elbows, hands, arm extras, neck


def sam3d_feats(f):
    """f: (N, T, 362) SAM 3D Body -> body-frame features (N, T, F). Torso frame: x = right->left shoulder, y = up
    (mid-hip -> neck), z = x cross y; origin neck; unit = shoulder width -> identical numbers for front and side views."""
    p = f[..., 0]
    K = f[..., 12:222].reshape(*f.shape[:-1], 70, 3)
    neck, ls, rs, lh, rh = K[..., 69, :], K[..., 5, :], K[..., 6, :], K[..., 9, :], K[..., 10, :]
    sw = np.linalg.norm(ls - rs, axis=-1, keepdims=True) + 1e-6
    x = (ls - rs) / sw
    up = neck - (lh + rh) / 2
    up = up - (up * x).sum(-1, keepdims=True) * x
    y = up / (np.linalg.norm(up, axis=-1, keepdims=True) + 1e-6)
    z = np.cross(x, y)
    R = np.stack([x, y, z], -2)                                                   # (..., 3, 3) rows = axes
    C = np.einsum("...ij,...kj->...ki", R, K - neck[..., None, :]) / sw[..., None]  # canonical joints
    out = [p, np.log(np.clip(f[..., 8], 1e-2, None)) * p, f[..., 9] * p, f[..., 10] * p, f[..., 11] * p]
    d = lambda a, b: np.linalg.norm(C[..., a, :] - C[..., b, :], axis=-1) * p
    for t in RT:
        out.append(d(t, LW))
    for t in LT:
        out.append(d(t, RW))
    out += [d(RW, LW), d(RT[1], 0), d(LT[1], 0), d(RW, 0), d(LW, 0)]
    hand = lambda ts, wr: np.linalg.norm(C[..., ts, :] - C[..., wr:wr + 1, :], axis=-1).min(-1) * p
    out += [hand(RT, LW), hand(LT, RW)]
    ear_mid = (C[..., 3, :] + C[..., 4, :]) / 2
    hd = C[..., 0, :] - ear_mid
    hd = hd / (np.linalg.norm(hd, axis=-1, keepdims=True) + 1e-6)
    out += [hd[..., 0] * p, hd[..., 1] * p, hd[..., 2] * p,
            np.arctan2(hd[..., 0], hd[..., 2] + 1e-6) * p, np.arcsin(np.clip(hd[..., 1], -1, 1)) * p]
    cols = np.stack(out, -1)
    return np.concatenate([cols, (C[..., UPPER, :] * p[..., None, None]).reshape(*p.shape, -1)], -1).astype(np.float32)


def load_parts(d, res, split):
    parts = [np.load(f, allow_pickle=True) for f in sorted(Path(d).glob(f"wilor{res}_{split}_part*.npz"))]
    assert parts, f"no wilor{res}_{split} parts in {d}"
    return np.concatenate([p["ids"] for p in parts]).astype(str), np.concatenate([p["feat"] for p in parts])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("wilor")
    ap.add_argument("name")
    ap.add_argument("--tr-res", default="360")
    ap.add_argument("--te-res", default="360")
    ap.add_argument("--mp16", default="", help="dir with mp16_{train,test}.npz (default DATA/../mp16)")
    a = ap.parse_args()
    D = Path(a.data)
    mpd = Path(a.mp16) if a.mp16 else D.parent / "mp16"
    w = pd.read_csv(D / "windows.csv")
    te_ids = pd.read_csv(D / "test_ids.csv").iloc[:, 0].astype(str).to_numpy()
    res = {}
    for split, order, r in (("train", w.clip_id.astype(str).to_numpy(), a.tr_res), ("test", te_ids, a.te_res)):
        if r == "sam3d":   # WILOR arg = directory with sam3d_{split}_part*.npz (scripts/44)
            parts = [np.load(q) for q in sorted(Path(a.wilor).glob(f"sam3d_{split}_part*.npz"))]
            ids = np.concatenate([q["ids"] for q in parts]); f = np.concatenate([q["feat"] for q in parts])
            f = f[pd.Series(np.arange(len(ids)), index=ids).loc[order].to_numpy()]
            res[split] = (order, sam3d_feats(f))
            continue
        ids, f = load_parts(a.wilor, r, split)
        f = f[pd.Series(np.arange(len(ids)), index=ids).loc[order].to_numpy()]
        m = np.load(mpd / f"mp16_{split}.npz")
        mf = m["feat"][pd.Series(np.arange(len(m["ids"])), index=m["ids"].astype(str)).loc[order].to_numpy()]
        res[split] = (order, feats(f, mf))
    x = res["train"][1].reshape(-1, res["train"][1].shape[-1])
    mu, sd = x.mean(0), x.std(0) + 1e-4
    (D / "pose").mkdir(exist_ok=True)
    for split, (order, ft) in res.items():
        z = np.clip((ft - mu) / sd, -5, 5).astype(np.float16)
        np.savez(D / "pose" / f"{a.name}_{split}.npz", ids=np.asarray(order).astype(str), feat=z)
        print(a.name, split, z.shape, "present", round(float(ft[..., 0].mean()), 3), flush=True)


if __name__ == "__main__":
    main()
