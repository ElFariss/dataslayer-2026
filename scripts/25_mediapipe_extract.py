"""MediaPipe face / pose / hand landmarks for every 1-s window (10 frames per window), train + test.

Per frame (F = 101 floats, zeros + presence flag 0 when not detected):
  face  (20): present, yaw, pitch, roll, tx, ty, tz (facial transformation matrix), the 10 FACE_KEYS blendshapes
              (8 eyeLook* gaze + 2 eyeBlink), nose-tip x, y and face width
  pose  (68): landmarks 0..16 (head, shoulders, elbows, wrists, hand points) x, y, z, visibility
  hands (16): up to 2 hands sorted by wrist x: present, wrist x/y, index-tip x/y, middle-MCP x/y, handedness(right) score
Output: <out>/mp_{train,test}.npz with keys ids (window ids) and feat (N, 10, F) float32.
Usage: 25_mediapipe_extract.py WINDOWS_CSV FRAMES_ROOT TEST_ROOT MODEL_DIR OUT_DIR [--workers 60] [--limit N]
"""
from __future__ import annotations

import argparse
import math
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

NF = 10
FACE_KEYS = ["eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
             "eyeLookUpLeft", "eyeLookUpRight", "eyeBlinkLeft", "eyeBlinkRight"]
F_FACE, F_POSE, F_HAND = 7 + len(FACE_KEYS) + 3, 17 * 4, 16
F = F_FACE + F_POSE + F_HAND
_M = {}


def _init(model_dir):
    os.environ["OMP_NUM_THREADS"] = "1"
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    md = Path(model_dir)
    _M["mp"] = mp
    _M["face"] = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(md / "face_landmarker.task")), num_faces=1,
        output_face_blendshapes=True, output_facial_transformation_matrixes=True))
    _M["pose"] = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(md / "pose_landmarker_full.task")), num_poses=1))
    _M["hand"] = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(md / "hand_landmarker.task")), num_hands=2))


def _face_from(img_np):
    mp = _M["mp"]
    f = _M["face"].detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img_np)))
    return f if f.face_landmarks else None


def frame_feat(path):
    v = np.zeros(F, np.float32)
    try:
        img = _M["mp"].Image.create_from_file(path)
    except Exception:
        return v
    arr = img.numpy_view()[:, :, :3]
    H, W = arr.shape[:2]
    p = _M["pose"].detect(img)
    f = None
    if p.pose_landmarks:
        lm = p.pose_landmarks[0][:17]
        v[F_FACE:F_FACE + F_POSE] = np.array([[q.x, q.y, q.z, q.visibility] for q in lm], np.float32).ravel()
        # faces are small in these frames: crop around the head (pose points 0-10), upscale, then run the face model
        hx = np.array([q.x for q in lm[:11]]) * W
        hy = np.array([q.y for q in lm[:11]]) * H
        sh = abs(lm[11].x - lm[12].x) * W
        side = max(64.0, 1.6 * max(np.ptp(hx), np.ptp(hy), 0.6 * sh))
        cx, cy = float(np.median(hx)), float(np.median(hy))
        x0, y0 = int(max(0, cx - side)), int(max(0, cy - side))
        x1, y1 = int(min(W, cx + side)), int(min(H, cy + side))
        if x1 - x0 > 16 and y1 - y0 > 16:
            import cv2
            crop = cv2.resize(arr[y0:y1, x0:x1], (384, 384), interpolation=cv2.INTER_LINEAR)
            f = _face_from(crop)
    if f is None:
        f = _face_from(arr)
    if f is not None:
        M = np.array(f.facial_transformation_matrixes[0], dtype=np.float64)
        R = M[:3, :3]
        yaw = math.atan2(-R[2, 0], math.hypot(R[2, 1], R[2, 2]))
        pitch = math.atan2(R[2, 1], R[2, 2])
        roll = math.atan2(R[1, 0], R[0, 0])
        bs = {c.category_name: c.score for c in f.face_blendshapes[0]}
        fl = f.face_landmarks[0]
        xs = [q.x for q in fl]
        v[:F_FACE] = [1, yaw, pitch, roll, M[0, 3] / 10, M[1, 3] / 10, M[2, 3] / 10, *[bs.get(k, 0.0) for k in FACE_KEYS],
                      fl[1].x, fl[1].y, max(xs) - min(xs)]
    h = _M["hand"].detect(img)
    if h.hand_landmarks:
        hs = sorted(zip(h.hand_landmarks, h.handedness), key=lambda t: t[0][0].x)[:2]
        for k, (lm, hd) in enumerate(hs):
            right = next((c.score for c in hd if c.category_name == "Right"), 1 - hd[0].score)
            o = F_FACE + F_POSE + 8 * k
            v[o:o + 8] = [1, lm[0].x, lm[0].y, lm[8].x, lm[8].y, lm[9].x, lm[9].y, right]
    return v


def window_feat(paths):
    return np.stack([frame_feat(p) for p in paths])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("windows")
    ap.add_argument("frames_root")
    ap.add_argument("test_root")
    ap.add_argument("model_dir")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=60)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    w = pd.read_csv(a.windows)
    rel = np.linspace(0, 29, NF).astype(int)
    tr_ids = w.clip_id.tolist()
    tr_items = [[str(Path(a.frames_root) / f"{r.frames_dir.split('data_frames/', 1)[1]}/{min(int(r.total_frames), int(r.start_frame) + int(k)):04d}.jpg")
                 for k in rel] for r in w.itertuples()]
    te_ids = sorted(os.listdir(a.test_root))
    te_items = []
    for t in te_ids:
        fs = sorted((Path(a.test_root) / t).glob("*.jpg"))
        te_items.append([str(fs[i]) for i in np.linspace(0, len(fs) - 1, NF).astype(int)])
    for split, ids, items in (("test", te_ids, te_items), ("train", tr_ids, tr_items)):
        if a.limit:
            ids, items = ids[:a.limit], items[:a.limit]
        t0 = time.time()
        with Pool(a.workers, initializer=_init, initargs=(a.model_dir,)) as pool:
            feats = []
            for i, x in enumerate(pool.imap(window_feat, items, chunksize=4)):
                feats.append(x)
                if i % 1000 == 0:
                    print(f"{split} {i}/{len(items)} {time.time() - t0:.0f}s", flush=True)
        feat = np.stack(feats).astype(np.float32)
        np.savez_compressed(out / f"mp_{split}.npz", ids=np.array(ids), feat=feat)
        det = feat[:, :, [0, F_FACE + 3, F_FACE + F_POSE]] != 0
        print(f"{split} done {feat.shape} in {time.time() - t0:.0f}s; detection rate face {det[..., 0].mean():.3f} "
              f"pose(nose vis>0) {det[..., 1].mean():.3f} hand {det[..., 2].mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
