"""Frozen V-JEPA 2.1 ViT-G/16 (2B, 384 px; official facebookresearch/vjepa2 code + checkpoint) features per 1-s window.

Input variants (user experiments, 18 Nov):
  raw       the 16 sampled frames as they are
  overlay   MediaPipe 30 fps pose + hands skeleton drawn ON the frames      (pose + video combined in one input)
  poseonly  the same skeleton drawn on a black canvas                       (separate pose stream for the "split" setup)
16 frames per window (linspace over 30), squashed to 384x384, ImageNet normalisation, bf16. Per window we keep the final
tokens pooled into 8 time steps x 4 spatial quadrants (2x2) x 1664 → feat (N, 8, 4, 1664) float16.
Usage: 37_vjepa21_extract.py MODE PART NPARTS --repo R --ckpt C --windows W --frames-root F --test-root T --chains CH
       --mp30 DIR --out OUT
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn
from torch.utils.data import DataLoader, Dataset

POSE_EDGES = [(0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10), (11, 12), (11, 13), (13, 15),
              (12, 14), (14, 16), (15, 17), (15, 19), (15, 21), (17, 19), (16, 18), (16, 20), (16, 22), (18, 20)]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
REL = np.linspace(0, 29, 16).astype(int)
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def draw(img, f):
    """Skeleton in fixed colours (body green, joints by type, two hands distinct) — identical for train and test."""
    H, W = img.shape[:2]
    p = f[:132].astype(np.float32).reshape(33, 4)
    pt = lambda j: (int(p[j, 0] * W), int(p[j, 1] * H))
    for a, b in POSE_EDGES:
        if p[a, 3] > 0.5 and p[b, 3] > 0.5:
            cv2.line(img, pt(a), pt(b), (0, 255, 0), 3, cv2.LINE_AA)
    for j in range(23):
        if p[j, 3] > 0.5:
            col = (0, 0, 255) if j <= 10 else ((255, 0, 255) if j >= 15 else (0, 200, 255))
            cv2.circle(img, pt(j), 5, col, -1, cv2.LINE_AA)
    for k in range(2):
        o = 132 + 44 * k
        if f[o] > 0:
            hp = f[o + 2:o + 44].astype(np.float32).reshape(21, 2)
            q = lambda i: (int(hp[i, 0] * W), int(hp[i, 1] * H))
            col = (255, 128, 0) if k == 0 else (0, 128, 255)
            for a, b in HAND_EDGES:
                cv2.line(img, q(a), q(b), col, 2, cv2.LINE_AA)
            cv2.circle(img, q(8), 5, (255, 255, 255), -1, cv2.LINE_AA)
    return img


class Clips(Dataset):
    def __init__(self, items, poses, mode):
        self.items, self.poses, self.mode = items, poses, mode

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        out = []
        pose = self.poses[i]() if self.mode in ("overlay", "poseonly") else None   # looked up lazily per window
        for k, path in enumerate(self.items[i]):
            img = cv2.imread(path)
            if img is None:
                img = np.zeros((360, 640, 3), np.uint8)
            if self.mode == "poseonly":
                img = np.zeros_like(img)
            if self.mode in ("overlay", "poseonly"):
                img = draw(img, pose[k])
            img = cv2.resize(img, (384, 384), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32)
            out.append((img - MEAN) / STD)
        return torch.from_numpy(np.stack(out)).permute(3, 0, 1, 2)  # C, T, H, W


def split_chains(path):
    ch = pd.read_csv(path)
    nid = ch.chain_id.max() + 1
    changed = True
    while changed:
        changed = False
        for _, g in ch.groupby("chain_id"):
            if len(g) >= 25:
                g = g.sort_values("pos")
                cut = g.iloc[5:-5].link_rmse.idxmax()
                cp = ch.loc[cut, "pos"]
                idx = g.index[g.pos >= cp]
                ch.loc[idx, "chain_id"] = nid
                ch.loc[idx, "pos"] -= cp
                nid += 1
                changed = True
                break
    return ch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["raw", "overlay", "poseonly"])
    ap.add_argument("part", type=int)
    ap.add_argument("nparts", type=int)
    for k in ("repo", "ckpt", "windows", "frames_root", "test_root", "mp30", "out"):
        ap.add_argument("--" + k.replace("_", "-"), dest=k, required=True)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--smoke-arch", default="", help="code-path test only: e.g. vit_large, random init, no checkpoint")
    a = ap.parse_args()
    sys.path.insert(0, a.repo)
    from app.vjepa_2_1.models import vision_transformer as vit
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    w = pd.read_csv(a.windows)
    pose16 = (Path(a.mp30) / "mp16_train.npz").exists()   # mp16: exactly the 16 sampled frames (scripts/38)
    pre = "mp16" if pose16 else "mp30"
    load = lambda f: {k: v for k, v in np.load(f).items()}   # materialise: npz zip handles must not be shared by loader workers
    mtr = load(Path(a.mp30) / f"{pre}_train.npz") if a.mode != "raw" else {"ids": np.array([]), "feat": None}
    mte = load(Path(a.mp30) / f"{pre}_test.npz") if a.mode != "raw" else {"ids": np.array([]), "feat": None}
    sel = (lambda f: f) if pose16 else (lambda f: f[REL])
    mi_tr = pd.Series(np.arange(len(mtr["ids"])), index=mtr["ids"]); mi_te = pd.Series(np.arange(len(mte["ids"])), index=mte["ids"])
    tr_items = [[str(Path(a.frames_root) / r.frames_dir.split("data_frames/", 1)[1] / f"{min(int(r.total_frames), int(r.start_frame) + int(k)):04d}.jpg")
                 for k in REL] for r in w.itertuples()]
    tr_pose = [(lambda c=str(c): sel(mtr["feat"][mi_tr[c]])) for c in w.clip_id] if a.mode != "raw" else [None] * len(w)
    te_ids = sorted(p.name for p in Path(a.test_root).iterdir())
    te_items, te_pose = [], []
    for t in te_ids:
        fs = sorted(str(p) for p in (Path(a.test_root) / t).glob("*.jpg"))
        idx = np.linspace(0, len(fs) - 1, 16).astype(int)
        te_items.append([fs[i] for i in idx])
        te_pose.append((lambda t=t, idx=idx: mte["feat"][mi_te[t]] if pose16 else mte["feat"][mi_te[t]][np.clip(idx, 0, 29)]) if a.mode != "raw" else None)
    enc = vit.__dict__[a.smoke_arch or "vit_gigantic_xformers"](patch_size=16, img_size=(384, 384), num_frames=64, tubelet_size=2, use_sdpa=True,
                                    use_SiLU=False, wide_SiLU=True, uniform_power=False, use_rope=True,
                                    img_temporal_dim_size=1, interpolate_rope=True)
    if not a.smoke_arch:
        sd = torch.load(a.ckpt, map_location="cpu", mmap=True, weights_only=False)["target_encoder"]
        sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}
        enc.load_state_dict(sd, strict=True)
        del sd
    enc = enc.to(torch.bfloat16).cuda().eval()
    for split, ids, items, poses in (("test", te_ids, te_items, te_pose), ("train", w.clip_id.tolist(), tr_items, tr_pose)):
        sl = slice(a.part, None, a.nparts)
        ids, items, poses = ids[sl], items[sl], poses[sl]
        if a.limit:
            ids, items, poses = ids[:a.limit], items[:a.limit], poses[:a.limit]
        dl = DataLoader(Clips(items, poses, a.mode), batch_size=a.bs, num_workers=6)
        res, t0 = [], time.time()
        for bi, x in enumerate(dl):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):   # RoPE runs in fp32: keep q/k/v consistent
                h = enc(x.cuda().to(torch.bfloat16)).float()            # B, 8*24*24, D
            B = h.shape[0]
            h = h.view(B, 8, 24, 24, -1).permute(0, 1, 4, 2, 3)          # B, 8, D, 24, 24
            q = Fn.adaptive_avg_pool2d(h.flatten(0, 1), 2).view(B, 8, -1, 4).permute(0, 1, 3, 2)
            res.append(q.cpu().numpy().astype(np.float16))
            if bi % 100 == 0:
                print(f"{a.mode} {split} part{a.part} batch {bi}/{len(dl)} {time.time() - t0:.0f}s", flush=True)
        np.savez(out / f"vj21_{a.mode}_{split}_part{a.part}.npz", ids=np.array(ids, dtype=str), feat=np.concatenate(res))
        print(f"{a.mode} {split} part{a.part} done {time.time() - t0:.0f}s", flush=True)
    print("VJ21_DONE", flush=True)


if __name__ == "__main__":
    main()
