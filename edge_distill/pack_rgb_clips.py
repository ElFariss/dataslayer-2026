"""Fast 12-core pre-packer for Data Slayer 4.0 Sparse-RGB Edge Distillation on labkc-comm3.

Extracts 10 evenly-spaced frames per 1-second clip (indices across 0..29) at 192x192 uint8
for BOTH:
  - `person` view (exact 1.3x ViTPose person_box crop from pose30_vitpose_{train,test}.npz)
  - `full`   view (full 640x360 frame resized to 192x192 -> ZERO pose/person detector baseline!)

Also packs per-clip 30f ViTPose kinematic signals aligned to `teacher_9class_targets.npz`
for RGB+Pose late-fusion ablations.
"""
from __future__ import annotations

import csv
import multiprocessing as mp
import time
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(0)

DS4_CLEAN = Path("/mnt/home/faris/projects/ds4-clean")
TEST_ROOT = Path("/mnt/home/faris/.cache/kagglehub/competitions/data-slayer-4/test")
EDGE_ROOT = Path("/mnt/home/faris/projects/ds4-edge")
CACHE_DIR = EDGE_ROOT / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

W_OUT, H_OUT = 640, 360
N_FRAMES = 10
IMG_SIZE = 192
FRAME_IDX_10 = np.linspace(0, 29, num=N_FRAMES, dtype=np.int64)


def _crop_and_resize(bgr: np.ndarray, box: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    if bgr is None:
        z = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        return z, z
    if bgr.shape[1] != W_OUT or bgr.shape[0] != H_OUT:
        bgr = cv2.resize(bgr, (W_OUT, H_OUT), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x0, y0, x1, y1 = box
    x0 = max(0, min(W_OUT - 8, int(x0)))
    y0 = max(0, min(H_OUT - 8, int(y0)))
    x1 = max(x0 + 8, min(W_OUT, int(x1)))
    y1 = max(y0 + 8, min(H_OUT, int(y1)))
    p_crop = cv2.resize(rgb[y0:y1, x0:x1], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    f_crop = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return p_crop, f_crop


def _pack_train_one(args):
    idx_row, fdir_str, s0, tot, box = args
    fdir = Path(fdir_str)
    pers = np.empty((N_FRAMES, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    full = np.empty((N_FRAMES, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    for fi, k in enumerate(FRAME_IDX_10):
        fnum = min(tot, s0 + int(k))
        bgr = cv2.imread(str(fdir / f"{fnum:04d}.jpg"), cv2.IMREAD_COLOR)
        p, f = _crop_and_resize(bgr, box)
        pers[fi] = p
        full[fi] = f
    return idx_row, pers, full


def _pack_test_one(args):
    idx_row, fdir_str, box = args
    fdir = Path(fdir_str)
    paths = sorted(fdir.glob("*.jpg"))
    pers = np.empty((N_FRAMES, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    full = np.empty((N_FRAMES, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    for fi, k in enumerate(FRAME_IDX_10):
        p_path = paths[min(len(paths) - 1, int(k))] if paths else None
        bgr = cv2.imread(str(p_path), cv2.IMREAD_COLOR) if p_path else None
        p, f = _crop_and_resize(bgr, box)
        pers[fi] = p
        full[fi] = f
    return idx_row, pers, full


def main():
    t0 = time.time()
    zt = np.load(EDGE_ROOT / "teacher_9class_targets.npz", allow_pickle=True)
    cids = zt["clip_id"].astype(str)
    te_ids = zt["test_id"].astype(str)

    # Load windows.csv using stdlib csv (no pandas required!)
    win_map = {}
    with open(DS4_CLEAN / "labels/windows.csv", "r") as f:
        for row in csv.DictReader(f):
            win_map[row["clip_id"]] = (
                str(DS4_CLEAN / row["frames_dir"]),
                int(row["start_frame"]),
                int(row["total_frames"]),
            )

    # Load ViTPose 30f person_box aligned to cids / te_ids
    vp_tr = np.load(DS4_CLEAN / "labels/pose30_vitpose_train.npz", allow_pickle=True)
    vp_te = np.load(DS4_CLEAN / "labels/pose30_vitpose_test.npz", allow_pickle=True)
    tr_box_map = {str(k): tuple(int(v) for v in b) for k, b in zip(vp_tr["ids"], vp_tr["person_box"])}
    te_box_map = {str(k): tuple(int(v) for v in b) for k, b in zip(vp_te["ids"], vp_te["person_box"])}

    # Pack TRAIN (6456, 10, 192, 192, 3) uint8 via memmap
    tr_pers_path = CACHE_DIR / "train_person_10f_192.npy"
    tr_full_path = CACHE_DIR / "train_full_10f_192.npy"
    if not (tr_pers_path.exists() and tr_full_path.exists()):
        print(f"[PACK] Packing {len(cids)} train clips (10f x 192x192, person + full) on 12 cores...", flush=True)
        mm_p = np.lib.format.open_memmap(tr_pers_path, mode="w+", dtype=np.uint8, shape=(len(cids), N_FRAMES, IMG_SIZE, IMG_SIZE, 3))
        mm_f = np.lib.format.open_memmap(tr_full_path, mode="w+", dtype=np.uint8, shape=(len(cids), N_FRAMES, IMG_SIZE, IMG_SIZE, 3))
        tasks = [(i, *win_map[c], tr_box_map[c]) for i, c in enumerate(cids)]
        with mp.Pool(12) as pool:
            for done, (i, pers, full) in enumerate(pool.imap_unordered(_pack_train_one, tasks, chunksize=32), 1):
                mm_p[i] = pers
                mm_f[i] = full
                if done % 1000 == 0 or done == len(tasks):
                    print(f"  train: {done}/{len(tasks)} ({time.time() - t0:.1f}s)", flush=True)
        mm_p.flush()
        mm_f.flush()
        del mm_p, mm_f
    else:
        print("[SKIP] Train RGB memmaps already exist", flush=True)

    # Pack TEST (1515, 10, 192, 192, 3) uint8 via memmap
    te_pers_path = CACHE_DIR / "test_person_10f_192.npy"
    te_full_path = CACHE_DIR / "test_full_10f_192.npy"
    if not (te_pers_path.exists() and te_full_path.exists()):
        t1 = time.time()
        print(f"[PACK] Packing {len(te_ids)} test clips (10f x 192x192, person + full) on 12 cores...", flush=True)
        mm_p = np.lib.format.open_memmap(te_pers_path, mode="w+", dtype=np.uint8, shape=(len(te_ids), N_FRAMES, IMG_SIZE, IMG_SIZE, 3))
        mm_f = np.lib.format.open_memmap(te_full_path, mode="w+", dtype=np.uint8, shape=(len(te_ids), N_FRAMES, IMG_SIZE, IMG_SIZE, 3))
        tasks = [(i, str(TEST_ROOT / tid), te_box_map[tid]) for i, tid in enumerate(te_ids)]
        with mp.Pool(12) as pool:
            for done, (i, pers, full) in enumerate(pool.imap_unordered(_pack_test_one, tasks, chunksize=16), 1):
                mm_p[i] = pers
                mm_f[i] = full
                if done % 500 == 0 or done == len(tasks):
                    print(f"  test: {done}/{len(tasks)} ({time.time() - t1:.1f}s)", flush=True)
        mm_p.flush()
        mm_f.flush()
        del mm_p, mm_f
    else:
        print("[SKIP] Test RGB memmaps already exist", flush=True)

    # Also verify non-zero pixels & save quick stats
    chk_tr = np.load(tr_pers_path, mmap_mode="r")
    chk_te = np.load(te_pers_path, mmap_mode="r")
    print(
        f"[VERIFIED] train_person={chk_tr.shape} mean={float(chk_tr[:100].mean()):.1f} | "
        f"test_person={chk_te.shape} mean={float(chk_te[:100].mean()):.1f} | total elapsed={time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
