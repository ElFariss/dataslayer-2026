"""MediaPipe pose (heavy, all 33 landmarks incl. index/pinky/thumb) + hands at the full 30 fps, in VIDEO (tracking) mode.

One job per sequence so the landmarkers track across frames (less jitter): a train video = its 1-s windows in order;
a test sequence = a reconstructed test chain (scripts/08 splitting) in position order.
Per frame (F = 220): pose 33 x (x, y, z, visibility); hands 2 x [present, right-hand score, 21 x (x, y)] sorted by wrist x.
Output OUT/mp30_{train,test}.npz: ids (window ids) and feat (N, 30, 220) float16.
Usage: 33_mp30_extract.py WINDOWS_CSV FRAMES_ROOT TEST_ROOT CHAINS_CSV MODEL_DIR OUT [--workers 64] [--limit N]
"""
import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

F_POSE, F_HAND = 33 * 4, 2 + 42
F = F_POSE + 2 * F_HAND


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


def run_seq(job):
    os.environ["OMP_NUM_THREADS"] = "1"
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    md, keys, wins = job
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(Path(md) / "pose_landmarker_heavy.task")),
        running_mode=vision.RunningMode.VIDEO, num_poses=1))
    hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(Path(md) / "hand_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO, num_hands=2))
    out, ts = [], 0
    for win in wins:
        arr = np.zeros((30, F), np.float32)
        for j, p in enumerate(win[:30]):
            ts += 33
            try:
                img = mp.Image.create_from_file(p)
            except Exception:
                continue
            pr = pose.detect_for_video(img, ts)
            if pr.pose_landmarks:
                arr[j, :F_POSE] = np.array([[q.x, q.y, q.z, q.visibility] for q in pr.pose_landmarks[0]], np.float32).ravel()
            hr = hands.detect_for_video(img, ts)
            if hr.hand_landmarks:
                hs = sorted(zip(hr.hand_landmarks, hr.handedness), key=lambda t: t[0][0].x)[:2]
                for k, (lm, hd) in enumerate(hs):
                    right = next((c.score for c in hd if c.category_name == "Right"), 1 - hd[0].score)
                    o = F_POSE + k * F_HAND
                    arr[j, o:o + 2] = [1, right]
                    arr[j, o + 2:o + F_HAND] = np.array([[q.x, q.y] for q in lm], np.float32).ravel()
        out.append(arr.astype(np.float16))
    pose.close(); hands.close()
    return keys, np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    for k in ("windows", "frames_root", "test_root", "chains", "model_dir", "out"):
        ap.add_argument(k)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    w = pd.read_csv(a.windows)
    jobs_tr = []
    for _, g in w.sort_values(["video_id", "sec_idx"]).groupby("video_id", sort=False):
        wins = []
        for r in g.itertuples():
            fd = Path(a.frames_root) / r.frames_dir.split("data_frames/", 1)[1]
            wins.append([str(fd / f"{min(int(r.total_frames), int(r.start_frame) + k):04d}.jpg") for k in range(30)])
        jobs_tr.append((a.model_dir, g.clip_id.tolist(), wins))
    ch = split_chains(a.chains).sort_values(["chain_id", "pos"])
    jobs_te = []
    for _, g in ch.groupby("chain_id"):
        wins = [sorted(str(p) for p in (Path(a.test_root) / t).glob("*.jpg")) for t in g.id]
        jobs_te.append((a.model_dir, g.id.tolist(), wins))
    for split, jobs in (("test", jobs_te), ("train", jobs_tr)):
        if a.limit:
            jobs = jobs[:a.limit]
        t0 = time.time()
        ids, feats = [], []
        with Pool(a.workers) as pool:
            for i, (k, f) in enumerate(pool.imap_unordered(run_seq, jobs)):
                ids += k; feats.append(f)
                if i % 50 == 0:
                    print(f"{split} seq {i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
        feat = np.concatenate(feats)
        np.savez(out / f"mp30_{split}.npz", ids=np.array(ids, dtype=str), feat=feat)
        pv = (feat[..., 3] > 0.5).mean(); hv = (feat[..., F_POSE] > 0).mean()
        print(f"{split} done {feat.shape} {time.time() - t0:.0f}s; nose visible {pv:.3f}, >=1 hand {hv:.3f}", flush=True)
    print("MP30_DONE", flush=True)


if __name__ == "__main__":
    main()
