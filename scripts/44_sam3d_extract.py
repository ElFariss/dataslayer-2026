"""SAM 3D Body (Meta, DINOv3 ViT-H+ variant; MHR body + both hands in 3D) for the sampled frames of every 1-s window.

Person box prompt per window = union of the visible MediaPipe (mp16) body + hand points over the window, +25% margin
(the exam taker; no extra detector). Frames: the same 16 per window as mp16 / WiLoR (--frames 8 keeps every 2nd).
Per frame (362): present, bbox/img (4), focal/img width (1), pred_cam_t (3), global_rot (3), 70 x 3 keypoints_3d (MHR70,
camera-aligned, metres, without cam_t), 70 x 2 keypoints_2d / img size.
Output OUT/sam3d_{split}_part{k}.npz: ids, feat (N, F, 362) float32.
Usage: 44_sam3d_extract.py --repo SAM3D_REPO --ckpt-dir DIR --windows W --frames-root F --test-root T --mp16 DIR --out OUT
       [--part K --nparts N --frames 16|8 --limit N]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REL = np.linspace(0, 29, 16).astype(int)
NF = 362


def window_box(mpw, W=640, H=360):
    P = mpw[:, :132].astype(np.float32).reshape(-1, 33, 4)
    pts = [P[..., :2][P[..., 3] > 0.5]]
    for k in range(2):
        o = 132 + 44 * k
        hp = mpw[:, o + 2:o + 44].astype(np.float32).reshape(-1, 21, 2)
        pts.append(hp[mpw[:, o] > 0].reshape(-1, 2))
    p = np.concatenate(pts)
    p = p[(p[:, 0] > -0.2) & (p[:, 0] < 1.2) & (p[:, 1] > -0.2) & (p[:, 1] < 1.2)]
    if len(p) < 5:
        return np.array([0, 0, W, H], np.float32)
    x0, y0 = p.min(0) * [W, H]; x1, y1 = p.max(0) * [W, H]
    mx, my = 0.25 * (x1 - x0) + 10, 0.25 * (y1 - y0) + 10
    return np.array([max(0, x0 - mx), max(0, y0 - my), min(W, x1 + mx), min(H, y1 + my)], np.float32)


def frame_feat(o, W, H):
    v = np.zeros(NF, np.float32)
    if not o:
        return v
    o = o[0]
    v[0] = 1
    v[1:5] = o["bbox"][:4] / [W, H, W, H]
    v[5] = float(np.asarray(o["focal_length"]).reshape(-1)[0]) / W
    v[6:9] = np.asarray(o["pred_cam_t"]).reshape(3)
    v[9:12] = np.asarray(o["global_rot"]).reshape(-1)[:3]
    v[12:222] = np.asarray(o["pred_keypoints_3d"])[:70].reshape(-1)
    v[222:362] = (np.asarray(o["pred_keypoints_2d"])[:70, :2] / [W, H]).reshape(-1)
    return v


def main():
    ap = argparse.ArgumentParser()
    for k in ("repo", "ckpt_dir", "windows", "frames_root", "test_root", "mp16", "out"):
        ap.add_argument("--" + k.replace("_", "-"), dest=k, required=True)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--splits", default="test,train")
    a = ap.parse_args()
    lock = Path(a.out) / f"part{a.part}.lock"     # a part started by hand is skipped when a queue reaches it later
    if lock.exists():
        print("PART_LOCKED", a.part, flush=True)
        return
    Path(a.out).mkdir(parents=True, exist_ok=True)
    lock.write_text("running")
    sys.path.insert(0, a.repo)
    from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body
    ck = Path(a.ckpt_dir)
    model, cfg = load_sam_3d_body(str(ck / "model.ckpt"), device=torch.device("cuda"), mhr_path=str(ck / "assets/mhr_model.pt"))
    est = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg, human_detector=None, human_segmentor=None, fov_estimator=None)
    keep = np.arange(16) if a.frames == 16 else np.arange(0, 16, 2)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    w = pd.read_csv(a.windows)
    te_ids = sorted(p.name for p in Path(a.test_root).iterdir())
    for split in a.splits.split(","):
        mp = np.load(Path(a.mp16) / f"mp16_{split}.npz")
        mi = pd.Series(np.arange(len(mp["ids"])), index=mp["ids"].astype(str))
        if split == "train":
            ids = w.clip_id.astype(str).tolist()
            items = [[str(Path(a.frames_root) / r.frames_dir.split("data_frames/", 1)[1] /
                          f"{min(int(r.total_frames), int(r.start_frame) + int(k)):04d}.jpg") for k in REL] for r in w.itertuples()]
        else:
            ids, items = te_ids, []
            for t in te_ids:
                fs = sorted(str(p) for p in (Path(a.test_root) / t).glob("*.jpg"))
                items.append([fs[i] for i in np.linspace(0, len(fs) - 1, 16).astype(int)])
        sel = list(range(a.part, len(ids), a.nparts))
        if a.limit:
            sel = sel[:a.limit]
        res, t0 = [], time.time()
        for j, i in enumerate(sel):
            box = window_box(mp["feat"][mi[ids[i]]])
            fr = []
            for k in keep:
                with torch.no_grad():
                    o = est.process_one_image(items[i][k], bboxes=box[None])
                fr.append(frame_feat(o, 640, 360))
            res.append(np.stack(fr))
            if j % 100 == 0:
                print(f"sam3d {split} part{a.part} {j}/{len(sel)} {time.time() - t0:.0f}s", flush=True)
        feat = np.stack(res)
        np.savez(out / f"sam3d_{split}_part{a.part}.npz", ids=np.array([ids[i] for i in sel], dtype=str), feat=feat)
        print(f"sam3d {split} part{a.part} done {feat.shape} {time.time() - t0:.0f}s present {feat[..., 0].mean():.3f}", flush=True)
    print("SAM3D_DONE", flush=True)


if __name__ == "__main__":
    main()
