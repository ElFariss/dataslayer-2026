"""Frozen V-JEPA 2 ViT-g features with 2-second context: for each 1-s window, a 32-frame clip spanning
[start - 15, start + 44] (frames clamped to the video), squashed to SIDE x SIDE, encoded by the frozen encoder of
facebook/vjepa2-vitg-fpc64-384-ssv2 (same frozen ViT-g encoder; its SSv2 probe is not used). Keeps the 16 per-tubelet
spatial means (16 x 1408). Test windows get context frames from their neighbours in the reconstructed test chains
(scripts/08 splitting); chain ends are clamped.
Usage: 31_vjepa_ctx_extract.py WINDOWS_CSV FRAMES_ROOT TEST_ROOT CHAINS_CSV OUT_DIR PART NPARTS [--side 288]
Writes OUT_DIR/ctx_{train,test}_partK.npz (ids, tmean float16).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.io import ImageReadMode, read_image
from transformers import VJEPA2ForVideoClassification

NF = 32
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)


class Clips(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return torch.stack([read_image(p, mode=ImageReadMode.RGB) for p in self.items[i]])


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
    for k in ("windows", "frames_root", "test_root", "chains", "out"):
        ap.add_argument(k)
    ap.add_argument("part", type=int)
    ap.add_argument("nparts", type=int)
    ap.add_argument("--side", type=int, default=288)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rel = np.linspace(-15, 44, NF).round().astype(int)
    w = pd.read_csv(a.windows)
    tr = []
    for r in w.itertuples():
        fd = Path(a.frames_root) / r.frames_dir.split("data_frames/", 1)[1]
        tr.append([str(fd / f"{int(np.clip(int(r.start_frame) + k, 1, int(r.total_frames))):04d}.jpg") for k in rel])
    ch = split_chains(a.chains).sort_values(["chain_id", "pos"])
    tfiles = {t: sorted(str(p) for p in (Path(a.test_root) / t).glob("*.jpg")) for t in ch.id}
    te, te_ids = [], []
    for _, g in ch.groupby("chain_id"):
        seq = sum((tfiles[i] for i in g.id), [])          # concatenated frames of the whole chain
        offs = np.cumsum([0] + [len(tfiles[i]) for i in g.id])
        for j, i in enumerate(g.id):
            te.append([seq[int(np.clip(offs[j] + k, 0, len(seq) - 1))] for k in rel])
            te_ids.append(i)
    model = VJEPA2ForVideoClassification.from_pretrained("facebook/vjepa2-vitg-fpc64-384-ssv2", torch_dtype=torch.bfloat16,
                                                         device_map="cuda", local_files_only=True, attn_implementation="sdpa").vjepa2.eval()
    mean, std = MEAN.cuda(), STD.cuda()
    for split, items, ids in (("train", tr, w.clip_id.tolist()), ("test", te, te_ids)):
        sl = slice(a.part, None, a.nparts)
        items, ids = items[sl], ids[sl]
        dl = DataLoader(Clips(items), batch_size=4, num_workers=6)
        res, t0 = [], time.time()
        for bi, clip in enumerate(dl):
            x = clip.cuda().float().div_(255)
            b, t = x.shape[:2]
            y = F.interpolate(x.flatten(0, 1), size=(a.side, a.side), mode="bilinear", antialias=True, align_corners=False)
            y = ((y.view(b, t, 3, a.side, a.side) - mean) / std).to(torch.bfloat16)
            with torch.no_grad():
                h = model(pixel_values_videos=y, skip_predictor=True).last_hidden_state.float()
            res.append(h.view(b, NF // 2, -1, h.shape[-1]).mean(2).cpu().numpy().astype(np.float16))
            if bi % 200 == 0:
                print(f"{split} part{a.part} batch {bi}/{len(dl)} {time.time() - t0:.0f}s", flush=True)
        np.savez(out / f"ctx_{split}_part{a.part}.npz", ids=np.array(ids, dtype=str), tmean=np.concatenate(res))
        print(f"{split} part{a.part} done {time.time() - t0:.0f}s", flush=True)
    print("CTX_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
