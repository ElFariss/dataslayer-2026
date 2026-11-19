"""Subject-level 5-fold CV split and 30-frame (1-second) clip windowing utilities."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd


NORMAL_BEHAVIORS = [
    "Checking_Smartwatch",
    "Looking_Around",
    "Thinking",
    "Writing_Answers",
]
CHEAT_BEHAVIORS = [
    "Looking_Under_the_Desk",
    "Reading_Hidden_Notes",
    "Repeated_Peeking",
    "Using_Smartwatch",
]
ALL_BEHAVIORS = NORMAL_BEHAVIORS + CHEAT_BEHAVIORS
BEHAVIOR_TO_ID = {name: idx for idx, name in enumerate(ALL_BEHAVIORS)}


def _subject_num(s: str) -> int:
    m = re.search(r"(\d+)", str(s))
    return int(m.group(1)) if m else 0


def create_or_load_folds(
    index_csv: Path = Path("artifacts/train_frames_index.csv"),
    folds_csv: Path = Path("artifacts/folds.csv"),
    n_splits: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign 26 subjects deterministically into 5 balanced folds."""
    if folds_csv.exists():
        return pd.read_csv(folds_csv)

    df = pd.read_csv(index_csv)
    subjects = sorted(df["subject"].unique(), key=_subject_num)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(subjects))
    subj_to_fold = {subjects[idx]: int(rank % n_splits) for rank, idx in enumerate(perm)}

    df = df.copy()
    df["fold"] = df["subject"].map(subj_to_fold)
    df["behavior_id"] = df["behavior"].map(BEHAVIOR_TO_ID)
    df["video_id"] = [f"{r.label_name}_{r.subject}_{r.angle}_{r.behavior}" for r in df.itertuples()]
    folds_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(folds_csv, index=False)
    return df


def build_clip_windows(
    videos_df: pd.DataFrame,
    clip_len: int = 30,
    stride: int = 30,
    include_tail: bool = False,
) -> pd.DataFrame:
    """Slice each video into fixed-length (30-frame = 1s) windows matching test clips."""
    rows = []
    for row in videos_df.itertuples():
        total = int(row.extracted_frames)
        sec_motions = ast.literal_eval(row.sec_motions) if isinstance(row.sec_motions, str) else list(row.sec_motions)
        starts = list(range(0, max(1, total - clip_len + 1), stride))
        if include_tail and total >= clip_len:
            last_start = total - clip_len
            if not starts or starts[-1] != last_start:
                starts.append(last_start)
        for clip_idx, s in enumerate(starts):
            e = min(s + clip_len, total)
            sec_idx = s // 30
            clip_motion = float(sec_motions[min(sec_idx, len(sec_motions) - 1)]) if sec_motions else 0.0
            rows.append({
                "clip_id": f"{row.video_id}__c{clip_idx:02d}",
                "video_id": row.video_id,
                "subject": row.subject,
                "fold": int(row.fold),
                "label": int(row.label),
                "label_name": row.label_name,
                "behavior": row.behavior,
                "behavior_id": int(row.behavior_id),
                "angle": row.angle,
                "frames_dir": row.frames_dir,
                "start_frame": int(s + 1),
                "end_frame": int(e),
                "sec_idx": int(sec_idx),
                "clip_motion": clip_motion,
                "total_frames": total,
            })
    return pd.DataFrame(rows)


def filter_active_train_clips(
    clips_df: pd.DataFrame,
    mode: str = "all",
    min_sec: int = 6,
    min_cheat_motion: float = 0.28,
) -> pd.DataFrame:
    """Filter or select training clips to avoid mislabeling neutral intro writing as cheat."""
    if mode == "all":
        return clips_df.reset_index(drop=True)
    if mode == "sec6_all":
        # Restrict both normal and cheat to sec >= 6 (active half)
        return clips_df[clips_df["sec_idx"] >= min_sec].reset_index(drop=True)
    if mode == "active_cheat":
        # Keep ALL normal clips (including sec 0..5 hard-negative normal writing!),
        # and keep cheat clips where sec_idx >= min_sec OR motion is clearly active
        keep = (clips_df["label"] == 0) | (clips_df["sec_idx"] >= min_sec) | (clips_df["clip_motion"] >= min_cheat_motion)
        return clips_df[keep].reset_index(drop=True)
    raise ValueError(f"Unknown train filter mode: {mode}")


def build_test_index(
    data_root: Path = Path.home() / ".cache/kagglehub/competitions/data-slayer-4",
) -> pd.DataFrame:
    """Load test sequence metadata ordered identically to sample_submission.csv."""
    sub_df = pd.read_csv(data_root / "sample_submission.csv")
    rows = []
    for seq_id in sub_df["id"]:
        seq_dir = data_root / "test" / seq_id
        frames = sorted(seq_dir.glob("*.jpg"))
        rows.append({
            "id": seq_id,
            "frames_dir": str(seq_dir),
            "num_frames": len(frames),
            "frame_files": [str(p) for p in frames],
        })
    return pd.DataFrame(rows)
