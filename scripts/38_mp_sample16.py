"""MediaPipe pose (heavy, 33 pts) + hands for exactly the 16 frames per 1-s window that V-JEPA 2.1 sees (linspace over 30).

Same per-frame layout as scripts/33 (F = 220): pose 33 x (x, y, z, vis); hands 2 x [present, right score, 21 x (x, y)].
IMAGE mode (frames are ~2 apart), one landmarker pair per worker process.
Output OUT/mp16_{train,test}.npz: ids, feat (N, 16, 220) float16.
Usage: 38_mp_sample16.py WINDOWS_CSV FRAMES_ROOT TEST_ROOT MODEL_DIR OUT [--workers N] [--limit N]
"""
import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

REL = np.linspace(0, 29, 16).astype(int)
F = 132 + 2 * 44
_M = {}


def _init(md):
    os.environ["OMP_NUM_THREADS"] = "1"
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    _M["mp"] = mp
    _M["pose"] = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(Path(md) / "pose_landmarker_heavy.task")), num_poses=1))
    _M["hand"] = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(Path(md) / "hand_landmarker.task")), num_hands=2))


def window(paths):
    arr = np.zeros((16, F), np.float32)
    for j, p in enumerate(paths):
        try:
            img = _M["mp"].Image.create_from_file(p)
        except Exception:
            continue
        pr = _M["pose"].detect(img)
        if pr.pose_landmarks:
            arr[j, :132] = np.array([[q.x, q.y, q.z, q.visibility] for q in pr.pose_landmarks[0]], np.float32).ravel()
        hr = _M["hand"].detect(img)
        if hr.hand_landmarks:
            hs = sorted(zip(hr.hand_landmarks, hr.handedness), key=lambda t: t[0][0].x)[:2]
            for k, (lm, hd) in enumerate(hs):
                right = next((c.score for c in hd if c.category_name == "Right"), 1 - hd[0].score)
                o = 132 + 44 * k
                arr[j, o:o + 2] = [1, right]
                arr[j, o + 2:o + 44] = np.array([[q.x, q.y] for q in lm], np.float32).ravel()
    return arr.astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    for k in ("windows", "frames_root", "test_root", "model_dir", "out"):
        ap.add_argument(k)
    ap.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 4) - 3))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    w = pd.read_csv(a.windows)
    tr = [[str(Path(a.frames_root) / r.frames_dir.split("data_frames/", 1)[1] / f"{min(int(r.total_frames), int(r.start_frame) + int(k)):04d}.jpg")
           for k in REL] for r in w.itertuples()]
    te_ids = sorted(p.name for p in Path(a.test_root).iterdir())
    te = []
    for t in te_ids:
        fs = sorted(str(p) for p in (Path(a.test_root) / t).glob("*.jpg"))
        te.append([fs[i] for i in np.linspace(0, len(fs) - 1, 16).astype(int)])
    for split, ids, items in (("test", te_ids, te), ("train", w.clip_id.astype(str).tolist(), tr)):
        if a.limit:
            ids, items = ids[:a.limit], items[:a.limit]
        t0 = time.time()
        with Pool(a.workers, initializer=_init, initargs=(a.model_dir,)) as pool:
            feat = np.stack(list(pool.imap(window, items, chunksize=8)))
        np.savez(out / f"mp16_{split}.npz", ids=np.array(ids, dtype=str), feat=feat)
        print(f"mp16 {split} {feat.shape} {time.time() - t0:.0f}s nose-visible {(feat[..., 3] > 0.5).mean():.3f}", flush=True)
    print("MP16_DONE", flush=True)


if __name__ == "__main__":
    main()
