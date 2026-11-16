"""Stream-extract 640x360 JPEGs for all 416 train videos (low-RAM cgroup safe) and compute motion profiles."""

import concurrent.futures
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import av
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


DATA_ROOT = Path.home() / ".cache/kagglehub/competitions/data-slayer-4"
OUT_FRAMES_ROOT = Path("data_frames/train")


def process_one_video(row_dict: dict) -> dict:
    cv2.setNumThreads(1)
    vp = Path(row_dict["path"])
    out_dir = OUT_FRAMES_ROOT / row_dict["label_name"] / row_dict["subject"] / vp.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    frame_diffs = []
    prev_tiny = None
    n_frames = 0

    with av.open(str(vp)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.thread_count = 2
        for i, av_frame in enumerate(container.decode(video=0), start=1):
            frm = av_frame.to_ndarray(format="rgb24")
            small = cv2.resize(frm, (640, 360), interpolation=cv2.INTER_AREA)
            out_path = out_dir / f"{i:04d}.jpg"
            if not out_path.exists():
                bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(out_path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            tiny = cv2.resize(small, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
            if prev_tiny is not None:
                frame_diffs.append(float(np.abs(tiny - prev_tiny).mean()))
            prev_tiny = tiny
            n_frames = i

    sec_motions = []
    for s in range(0, len(frame_diffs), 30):
        chunk = frame_diffs[s : s + 30]
        if len(chunk) >= 15:
            sec_motions.append(round(float(np.mean(chunk)), 3))

    return {
        "path": str(vp),
        "label_name": row_dict["label_name"],
        "label": row_dict["label"],
        "subject": row_dict["subject"],
        "angle": row_dict["angle"],
        "behavior": row_dict["behavior"],
        "frames_dir": str(out_dir),
        "extracted_frames": n_frames,
        "mean_motion": round(float(np.mean(frame_diffs)), 3) if frame_diffs else 0.0,
        "min_sec_motion": min(sec_motions) if sec_motions else 0.0,
        "max_sec_motion": max(sec_motions) if sec_motions else 0.0,
        "sec_motions": sec_motions,
    }


def make_contact_sheet(df: pd.DataFrame) -> None:
    grid = Image.new("RGB", (640 * 4, 360 * 3))
    r_cheat = df[(df["subject"] == "subject_14") & (df["behavior"] == "Looking_Under_the_Desk") & (df["angle"] == "front")].iloc[0]
    fdir_c = Path(r_cheat["frames_dir"])
    for i, sec in enumerate([1, 5, 9, 13]):
        idx = min(sec * 30 + 15, int(r_cheat["extracted_frames"]))
        im = Image.open(fdir_c / f"{idx:04d}.jpg").copy()
        ImageDraw.Draw(im).text((10, 10), f"CHEAT s14 LookingUnderDesk sec={sec}", fill=(255, 64, 64))
        grid.paste(im, (i * 640, 0))

    r_norm = df[(df["subject"] == "subject_14") & (df["behavior"] == "Checking_Smartwatch") & (df["angle"] == "front")].iloc[0]
    fdir_n = Path(r_norm["frames_dir"])
    for i, sec in enumerate([1, 5, 9, 13]):
        idx = min(sec * 30 + 15, int(r_norm["extracted_frames"]))
        im = Image.open(fdir_n / f"{idx:04d}.jpg").copy()
        ImageDraw.Draw(im).text((10, 10), f"NORM s14 CheckingWatch sec={sec}", fill=(64, 255, 64))
        grid.paste(im, (i * 640, 360))

    for j, tname in enumerate(["test_seq_00001", "test_seq_00050", "test_seq_00300", "test_seq_01000"]):
        im = Image.open(DATA_ROOT / "test" / tname / "15.jpg").copy()
        ImageDraw.Draw(im).text((10, 10), f"TEST {tname} f15", fill=(255, 255, 64))
        grid.paste(im, (j * 640, 720))

    grid.save("artifacts/eda_contact_sheet.jpg", quality=85)


def main() -> None:
    meta_df = pd.read_csv("artifacts/train_metadata.csv")
    rows = meta_df.to_dict(orient="records")
    print(f"Extracting 640x360 frames for {len(rows)} videos using 6 streaming workers...", flush=True)

    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for idx, res in enumerate(ex.map(process_one_video, rows), start=1):
            results.append(res)
            if idx % 50 == 0 or idx == len(rows):
                print(f"  processed {idx}/{len(rows)} videos", flush=True)

    out_df = pd.DataFrame(results)
    out_df.to_csv("artifacts/train_frames_index.csv", index=False)
    print(f"Done! Total extracted frames: {out_df['extracted_frames'].sum()}", flush=True)
    print("\nMean/min/max per-second motion by behavior:", flush=True)
    summary = out_df.groupby(["label_name", "behavior"])[["mean_motion", "min_sec_motion", "max_sec_motion"]].mean().round(3)
    print(summary.to_string(), flush=True)

    print("\nSample sec_motions for subject_14 (front):", flush=True)
    s14 = out_df[(out_df["subject"] == "subject_14") & (out_df["angle"] == "front")]
    for _, r in s14.iterrows():
        print(f"  {r['label_name']:6s} {r['behavior']:24s} -> {r['sec_motions']}", flush=True)

    make_contact_sheet(out_df)
    print("Saved artifacts/eda_contact_sheet.jpg", flush=True)


if __name__ == "__main__":
    main()
