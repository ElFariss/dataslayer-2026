"""Thorough EDA of Data Slayer 4.0 train videos and test frame sequences."""

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
import timm
from PIL import Image


def inspect_video_av(path: Path) -> dict:
    info = {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "av_ok": False,
        "width": None,
        "height": None,
        "codec": None,
        "fps": None,
        "num_frames": None,
        "duration_s": None,
        "rotation": 0,
    }
    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            info["av_ok"] = True
            info["width"] = stream.codec_context.width
            info["height"] = stream.codec_context.height
            info["codec"] = stream.codec_context.name
            info["fps"] = float(stream.average_rate) if stream.average_rate else None
            info["num_frames"] = stream.frames
            if stream.duration and stream.time_base:
                info["duration_s"] = float(stream.duration * stream.time_base)
            elif container.duration:
                info["duration_s"] = float(container.duration / 1e6)
            # Check display matrix / rotation
            for sd in stream.side_data:
                if hasattr(sd, "type") and "DISPLAYMATRIX" in str(sd.type).upper():
                    info["rotation"] = getattr(sd, "rotation", 0)
            if not info["rotation"] and stream.metadata:
                rot = stream.metadata.get("rotate")
                if rot is not None:
                    info["rotation"] = int(rot)
            if not info["num_frames"] or info["num_frames"] == 0:
                # fallback count via cv2
                cap = cv2.VideoCapture(str(path))
                info["num_frames"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def main() -> None:
    data_root = Path.home() / ".cache/kagglehub/competitions/data-slayer-4"
    print(f"Dataset root: {data_root}")

    # 1. Sample submission check
    sub_df = pd.read_csv(data_root / "sample_submission.csv")
    print(f"\n=== sample_submission.csv ===")
    print(f"Shape: {sub_df.shape}, Columns: {list(sub_df.columns)}")
    print(sub_df.head(5))
    print(f"Label value counts:\n{sub_df['label'].value_counts(dropna=False)}")

    # 2. Scan train videos
    train_rows = []
    for label_name, label_id in [("normal", 0), ("cheat", 1)]:
        cat_dir = data_root / "train" / label_name
        for subj_dir in sorted(cat_dir.iterdir()):
            if not subj_dir.is_dir():
                continue
            subject = subj_dir.name
            for vid_path in sorted(subj_dir.iterdir()):
                if not vid_path.is_file():
                    continue
                stem = vid_path.stem
                parts = stem.split("_", 1)
                angle = parts[0].lower() if len(parts) == 2 else "unknown"
                behavior = parts[1] if len(parts) == 2 else stem
                meta = inspect_video_av(vid_path)
                meta.update({
                    "label_name": label_name,
                    "label": label_id,
                    "subject": subject,
                    "angle": angle,
                    "behavior": behavior,
                    "filename": vid_path.name,
                })
                train_rows.append(meta)

    train_df = pd.DataFrame(train_rows)
    print(f"\n=== Train Videos Summary ===")
    print(f"Total train videos: {len(train_df)}")
    print(f"Unique subjects: {train_df['subject'].nunique()} -> {sorted(train_df['subject'].unique())}")
    print(f"Videos per subject (min/max): {train_df.groupby('subject').size().min()} / {train_df.groupby('subject').size().max()}")
    print(f"Label counts:\n{train_df['label'].value_counts()}")
    print(f"Angle counts:\n{train_df['angle'].value_counts()}")
    print(f"Behavior counts:\n{train_df.groupby(['label_name', 'behavior']).size()}")
    print(f"AV ok count: {train_df['av_ok'].sum()} / {len(train_df)}")
    print(f"Resolutions (width x height):\n{train_df.groupby(['width', 'height', 'rotation']).size()}")
    print(f"Codecs:\n{train_df['codec'].value_counts(dropna=False)}")
    print(f"FPS summary:\n{train_df['fps'].describe()}")
    print(f"Num frames summary:\n{train_df['num_frames'].describe()}")
    print(f"Duration (s) summary:\n{train_df['duration_s'].describe()}")
    print("Shortest 5 videos:")
    print(train_df.nsmallest(5, "duration_s")[["label_name", "subject", "filename", "width", "height", "rotation", "fps", "num_frames", "duration_s"]])
    print("Longest 5 videos:")
    print(train_df.nlargest(5, "duration_s")[["label_name", "subject", "filename", "width", "height", "rotation", "fps", "num_frames", "duration_s"]])

    # Check cv2 vs PyAV decoded orientation on 2 sample videos (including one with rotation != 0 if any)
    for idx in [0, len(train_df) // 2]:
        vp = Path(train_df.iloc[idx]["path"])
        cap = cv2.VideoCapture(str(vp))
        ret, frame_cv = cap.read()
        cap.release()
        with av.open(str(vp)) as container:
            frame_av = next(container.decode(video=0)).to_ndarray(format="rgb24")
        print(f"Sample decode check [{vp.name}] rot={train_df.iloc[idx]['rotation']}: cv2={frame_cv.shape if ret else None}, av={frame_av.shape}")

    # 3. Scan test sequences
    test_dir = data_root / "test"
    test_seqs = sorted([d for d in test_dir.iterdir() if d.is_dir()])
    print(f"\n=== Test Sequences Summary ===")
    print(f"Total test sequence dirs: {len(test_seqs)}")
    sub_ids = list(sub_df["id"])
    dir_ids = [d.name for d in test_seqs]
    print(f"IDs match sample_submission exactly: {sub_ids == dir_ids}, same set: {set(sub_ids) == set(dir_ids)}")

    frame_counts = Counter()
    ext_counts = Counter()
    test_sizes = Counter()
    for d in test_seqs:
        imgs = sorted(d.iterdir())
        frame_counts[len(imgs)] += 1
        for p in imgs:
            ext_counts[p.suffix.lower()] += 1
    # Check image resolutions across a sample of 50 test seqs (first frame each)
    for d in test_seqs[:50]:
        first_img = sorted(d.iterdir())[0]
        with Image.open(first_img) as im:
            test_sizes[im.size] += 1
    print(f"Frame count distribution across test seqs: {dict(frame_counts)}")
    print(f"File extensions in test seqs: {dict(ext_counts)}")
    print(f"Image sizes (W x H) in first 50 test seqs: {dict(test_sizes)}")

    # Verify already-cached timm / HF models quickly (offline check)
    print("\n=== Cached DINOv3 / V-JEPA 2 check ===")
    for tname in ["vit_small_patch16_dinov3.lvd1689m", "vit_base_patch16_dinov3.lvd1689m", "vit_large_patch16_dinov3.lvd1689m"]:
        try:
            m = timm.create_model(tname, pretrained=True)
            print(f"  [OK] timm:{tname}: {sum(p.numel() for p in m.parameters())/1e6:.1f}M")
            del m
        except Exception as exc:
            print(f"  [FAIL] timm:{tname}: {type(exc).__name__}: {str(exc)[:180]}")

    out_dir = Path("artifacts")
    out_dir.mkdir(exist_ok=True)
    train_df.to_csv(out_dir / "train_metadata.csv", index=False)
    pd.DataFrame({"id": dir_ids, "num_frames": [len(list(d.iterdir())) for d in test_seqs]}).to_csv(out_dir / "test_metadata.csv", index=False)
    print(f"\nSaved train metadata to {out_dir / 'train_metadata.csv'} and test metadata to {out_dir / 'test_metadata.csv'}")


if __name__ == "__main__":
    main()
