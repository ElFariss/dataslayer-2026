"""Strictly compliant chain-free 30 fps MediaPipe extraction (per-window isolated VIDEO tracking).

Fixes the compliance issue in scripts/33_mp30_extract.py:
  - NEVER loads test_chains.csv and NEVER shares tracking state across windows.
  - Each 1-second (30-frame) window creates fresh PoseLandmarker + HandLandmarker instances
    in RunningMode.VIDEO, tracks the 30 frames within that window only, and closes them.
  - Preserves exact windows.csv order (train) and test_ids.csv order (test).
  - Exact same per-frame feature layout as scripts/33 (F = 220: pose 33 x 4 + 2 hands x 44).
"""
from __future__ import annotations

import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

F_POSE, F_HAND = 33 * 4, 2 + 42
F = F_POSE + 2 * F_HAND


def run_window(job: tuple[str, str, list[str]]) -> tuple[str, np.ndarray]:
    os.environ["OMP_NUM_THREADS"] = "1"
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    md, key, frame_paths = job
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(Path(md) / "pose_landmarker_heavy.task")),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    ))
    hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(Path(md) / "hand_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    ))
    arr = np.zeros((30, F), dtype=np.float32)
    ts = 0
    for j, p in enumerate(frame_paths[:30]):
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
                right = next((c.score for c in hd if c.category_name == "Right"), 1.0 - hd[0].score)
                o = F_POSE + k * F_HAND
                arr[j, o:o + 2] = [1.0, right]
                arr[j, o + 2:o + F_HAND] = np.array([[q.x, q.y] for q in lm], np.float32).ravel()
    pose.close()
    hands.close()
    return key, arr.astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("windows")
    ap.add_argument("frames_root")
    ap.add_argument("test_ids")
    ap.add_argument("test_root")
    ap.add_argument("model_dir")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--done-marker", default="")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    w = pd.read_csv(a.windows)
    te_ids = pd.read_csv(a.test_ids).iloc[:, 0].astype(str).tolist()

    jobs_tr = []
    for r in w.itertuples():
        fd = Path(a.frames_root) / r.frames_dir.split("data_frames/", 1)[1]
        paths = [str(fd / f"{min(int(r.total_frames), int(r.start_frame) + k):04d}.jpg") for k in range(30)]
        jobs_tr.append((a.model_dir, str(r.clip_id), paths))

    jobs_te = []
    for tid in te_ids:
        paths = sorted(str(p) for p in (Path(a.test_root) / tid).glob("*.jpg"))
        jobs_te.append((a.model_dir, tid, paths))

    for split, jobs in (("test", jobs_te), ("train", jobs_tr)):
        if a.limit > 0:
            jobs = jobs[:a.limit]
        t0 = time.time()
        ids, feats = [], []
        with Pool(a.workers) as pool:
            for i, (k, f) in enumerate(pool.imap(run_window, jobs, chunksize=2)):
                ids.append(k)
                feats.append(f)
                if i % 250 == 0 or (i + 1) == len(jobs):
                    print(f"[mp30_clean {split}] {i+1}/{len(jobs)} {time.time()-t0:.1f}s", flush=True)
        feat = np.stack(feats, axis=0)
        if a.limit == 0:
            np.savez(out / f"mp30_clean_{split}.npz", ids=np.array(ids, dtype=str), feat=feat)
        pv = float((feat[..., 3] > 0.5).mean())
        hv = float((feat[..., F_POSE] > 0).mean())
        print(f"[mp30_clean {split}] DONE shape={feat.shape} dtype={feat.dtype} {time.time()-t0:.1f}s nose_vis={pv:.3f} hand_vis={hv:.3f}", flush=True)

    if a.limit == 0 and a.done_marker:
        dm = Path(a.done_marker)
        dm.parent.mkdir(parents=True, exist_ok=True)
        dm.write_text("ok\n")
        print(f"Wrote marker {dm}", flush=True)


if __name__ == "__main__":
    main()
