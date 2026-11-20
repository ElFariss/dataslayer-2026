"""WiLoR (3D hand localisation + MANO reconstruction, via the wilor-mini package) for the 16 sampled frames per 1-s window
(the same frames V-JEPA 2.1 / mp16 use: linspace over 30).

  --res 360   the 640x360 JPEG frames (train data_frames + test folders)       -> deployable features
  --res 720   train only, decoded from the original 1280x720 .MOV videos       -> upper bound for the "upscale" gate

Per frame, two hand slots (slot 0 = best left-classified detection, slot 1 = best right; a second detection of the same
side fills the empty slot). Per slot (118): present, is_right, det conf, bbox (x0,y0,x1,y1)/img size, 21x3 MANO joints
(hand-local, metres), cam_t_full (3, camera translation in the full image), 21x2 projected joints / img size,
global_orient (3, axis-angle). Output OUT/wilor{res}_{split}_part{k}.npz: ids, feat (N, 16, 236) float32.
Usage: 41_wilor_extract.py --res 360|720 --part K --nparts N --windows W --frames-root F --test-root T
       [--folds FOLDS --videos-root V] --weights DIR --out OUT
"""
import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

REL = np.linspace(0, 29, 16).astype(int)
SLOT = 118


def load_pipe(weights, dev):
    from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import WiLorHandPose3dEstimationPipeline
    return WiLorHandPose3dEstimationPipeline(device=dev, dtype=torch.float16, verbose=False, wilor_pretrained_dir=weights)


@torch.no_grad()
def run_frames(pipe, imgs):
    """imgs: list of RGB uint8 frames (same size). Returns (len(imgs), 236) float32 — batched version of pipe.predict."""
    from wilor_mini.utils import utils
    out = np.zeros((len(imgs), 2 * SLOT), np.float32)
    H, W = imgs[0].shape[:2]
    img_size = np.array([W, H], np.float32)
    dets = pipe.hand_detector(imgs, conf=0.3, verbose=False)
    jobs = []                                                  # (frame, slot, bbox, is_right, conf)
    for fi, d in enumerate(dets):
        if d.boxes is None or len(d.boxes) == 0:
            continue
        b = d.boxes.data.cpu().numpy()                          # x0,y0,x1,y1,conf,cls
        b = b[np.argsort(-b[:, 4])]
        taken, used = {}, set()
        for j, row in enumerate(b):
            s = int(row[5] > 0.5)
            if s not in taken:
                taken[s] = row; used.add(j)
        for j, row in enumerate(b):
            if len(taken) == 2:
                break
            if j not in used:
                taken[1 - next(iter(taken))] = row; used.add(j)
        for s, row in taken.items():
            jobs.append((fi, s, row[:4].astype(np.float32), float(row[5] > 0.5), float(row[4])))
    if not jobs:
        return out
    patches, meta = [], []
    for fi, s, bb, right, conf in jobs:
        center = (bb[2:4] + bb[0:2]) / 2.0
        size = float((2.5 * (bb[2:4] - bb[0:2])).max())
        p, _ = utils.generate_image_patch_cv2(imgs[fi], center[0], center[1], size, size, 256, 256, right == 0, 1.0, 0,
                                              border_mode=cv2.BORDER_CONSTANT)
        patches.append(p)
        meta.append((fi, s, bb, right, conf, center, size))
    x = torch.from_numpy(np.stack(patches)).to(device=pipe.device, dtype=pipe.dtype)
    o = {k: v.float().cpu().numpy() for k, v in pipe.wilor_model(x).items()}
    focal = pipe.FOCAL_LENGTH / pipe.IMAGE_SIZE * img_size.max()
    for i, (fi, s, bb, right, conf, center, size) in enumerate(meta):
        cam = o["pred_cam"][i:i + 1].copy()
        cam[:, 1] *= (2 * right - 1)
        kp = o["pred_keypoints_3d"][i].copy()
        go = o["global_orient"][i].reshape(-1)[:3].copy()
        if right == 0:
            kp[:, 0] = -kp[:, 0]
        t = utils.cam_crop_to_full(cam, center[None], size, img_size[None], focal)
        k2 = utils.perspective_projection(kp[None], translation=t, focal_length=np.array([focal] * 2)[None],
                                          camera_center=img_size[None] / 2)[0]
        v = np.concatenate([[1.0, right, conf], bb / np.tile(img_size, 2), kp.ravel(), t.ravel(),
                            (k2 / img_size).ravel(), go]).astype(np.float32)
        out[fi, s * SLOT:(s + 1) * SLOT] = v[:SLOT]
    return out


def read_rgb(p):
    im = cv2.imread(p)
    return np.zeros((704, 768, 3) if "/sr_frames/" in p else (360, 640, 3), np.uint8) if im is None else cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


class Frames360(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return np.stack([read_rgb(p) for p in self.items[i]])


class Video720(torch.utils.data.Dataset):
    """One item = one train video: decode the original .MOV once, return the 16 needed frames for each of its windows."""
    def __init__(self, groups):
        self.groups = groups                                    # list of (mov_path, [(row_idx, [frame numbers 1-based])])

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, i):
        import av
        path, wins = self.groups[i]
        need = sorted({n for _, ns in wins for n in ns})
        got, needset = {}, set(need)
        with av.open(path) as c:
            c.streams.video[0].thread_type = "AUTO"; c.streams.video[0].thread_count = 4
            for k, fr in enumerate(c.decode(video=0), start=1):
                if k in needset:
                    got[k] = fr.to_ndarray(format="rgb24")
                if k >= need[-1]:
                    break
        mx = max(got)
        return [(ri, np.stack([got.get(n, got[mx]) for n in ns])) for ri, ns in wins]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", choices=["360", "720", "sr"], required=True)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    for k in ("windows", "frames_root", "test_root", "weights", "out", "folds", "videos_root", "sr_root"):
        ap.add_argument("--" + k.replace("_", "-"), dest=k, default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids-file", default="", help="only these window ids (train clip ids and/or test ids)")
    ap.add_argument("--tag", default="", help="suffix for the output part name")
    ap.add_argument("--faris-data", default="/home/fariselhakim/.cache/kagglehub/competitions/data-slayer-4")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    pipe = load_pipe(a.weights, dev)
    w = pd.read_csv(a.windows)
    frame_no = lambda r: [min(int(r.total_frames), int(r.start_frame) + int(k)) for k in REL]
    sl = slice(a.part, None, a.nparts)
    if a.res in ("360", "sr"):
        te_ids = sorted(p.name for p in Path(a.test_root).iterdir())
        te_items = []
        for t in te_ids:
            fs = sorted(str(p) for p in (Path(a.test_root) / t).glob("*.jpg"))
            te_items.append([fs[i] for i in np.linspace(0, len(fs) - 1, 16).astype(int)])
        tr_items = [[str(Path(a.frames_root) / r.frames_dir.split("data_frames/", 1)[1] / f"{n:04d}.jpg") for n in frame_no(r)]
                    for r in w.itertuples()]
        if a.res == "sr":   # SeedVR2 person crops (scripts/43 infer): SR_ROOT/<id>/00..15.jpg
            te_items = [[str(Path(a.sr_root) / t / f"{k:02d}.jpg") for k in range(16)] for t in te_ids]
            tr_items = [[str(Path(a.sr_root) / c / f"{k:02d}.jpg") for k in range(16)] for c in w.clip_id.astype(str)]
        for split, ids, items in (("test", te_ids, te_items), ("train", w.clip_id.astype(str).tolist(), tr_items)):
            if a.ids_file:
                keep = set(pd.read_csv(a.ids_file, header=None)[0].astype(str))
                sel_i = [i for i, x in enumerate(ids) if x in keep]
                ids, items = [ids[i] for i in sel_i], [items[i] for i in sel_i]
                if not ids:
                    continue
            ids, items = ids[sl], items[sl]
            if a.limit:
                ids, items = ids[:a.limit], items[:a.limit]
            dl = torch.utils.data.DataLoader(Frames360(items), batch_size=None, num_workers=6, prefetch_factor=4)
            res, t0 = [], time.time()
            for bi, x in enumerate(dl):
                res.append(run_frames(pipe, list(x.numpy())))
                if bi % 500 == 0:
                    print(f"wilor{a.res} {split} part{a.part} {bi}/{len(items)} {time.time() - t0:.0f}s", flush=True)
            feat = np.stack(res)
            np.savez(out / f"wilor{a.res}_{split}_part{a.part}{a.tag}.npz", ids=np.array(ids, dtype=str), feat=feat)
            print(f"wilor{a.res} {split} part{a.part} done {feat.shape} {time.time() - t0:.0f}s hands/frame "
                  f"{(feat[..., 0] + feat[..., SLOT]).mean():.2f}", flush=True)
    else:
        f = pd.read_csv(a.folds).set_index("video_id")
        groups = []
        for v, g in w.groupby("video_id", sort=True):
            mov = f.loc[v, "path"].replace(a.faris_data, a.videos_root)
            groups.append((mov, [(int(i), frame_no(r)) for i, r in zip(g.index, g.itertuples())]))
        groups = groups[sl]
        if a.limit:
            groups = groups[:a.limit]
        dl = torch.utils.data.DataLoader(Video720(groups), batch_size=None, num_workers=3, prefetch_factor=1,
                                         multiprocessing_context="spawn")   # forked workers deadlock in the HEVC decoder
        rows, res, t0 = [], [], time.time()
        for vi, wins in enumerate(dl):
            for ri, x in wins:
                rows.append(ri)
                res.append(run_frames(pipe, list(np.asarray(x))))
            print(f"wilor720 train part{a.part} video {vi + 1}/{len(groups)} {time.time() - t0:.0f}s", flush=True)
        feat = np.stack(res)
        np.savez(out / f"wilor720_train_part{a.part}.npz", ids=w.clip_id.astype(str).to_numpy()[rows].astype(str), feat=feat)
        print(f"wilor720 train part{a.part} done {feat.shape} {time.time() - t0:.0f}s hands/frame "
              f"{(feat[..., 0] + feat[..., SLOT]).mean():.2f}", flush=True)
    print("WILOR_DONE", flush=True)


if __name__ == "__main__":
    main()
