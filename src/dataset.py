"""Fast PyTorch datasets and GPU-friendly clip preprocessing for Data Slayer 4.0."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.io import ImageReadMode, read_image


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def sample_frame_indices(
    clip_len: int,
    num_frames: int,
    jitter: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample `num_frames` ordered indices in [0, clip_len - 1]."""
    if num_frames >= clip_len:
        return np.arange(clip_len, dtype=np.int64)
    if not jitter:
        return np.linspace(0, clip_len - 1, num_frames, dtype=np.int64)
    # Stratified random sampling across bins
    edges = np.linspace(0, clip_len, num_frames + 1)
    idx = []
    gen = rng if rng is not None else np.random.default_rng()
    for i in range(num_frames):
        lo = int(np.floor(edges[i]))
        hi = max(lo + 1, int(np.floor(edges[i + 1])))
        idx.append(int(gen.integers(lo, min(hi, clip_len))))
    return np.asarray(idx, dtype=np.int64)


class TrainClipDataset(Dataset):
    """Loads 30-frame 1s clips from pre-extracted 640x360 JPEG folders."""

    def __init__(
        self,
        clips_df: pd.DataFrame,
        num_frames: int = 8,
        clip_len: int = 30,
        is_train: bool = True,
        random_window_jitter: int = 0,
        seed: int = 42,
    ) -> None:
        self.df = clips_df.reset_index(drop=True)
        self.num_frames = int(num_frames)
        self.clip_len = int(clip_len)
        self.is_train = bool(is_train)
        self.random_window_jitter = int(random_window_jitter)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        frames_dir = Path(row["frames_dir"])
        total = int(row["total_frames"])
        start = int(row["start_frame"])  # 1-indexed

        rng = np.random.default_rng(self.seed + idx * 1009 + int(torch.randint(0, 100000, (1,)).item())) if self.is_train else None
        if self.is_train and self.random_window_jitter > 0:
            shift = int(rng.integers(-self.random_window_jitter, self.random_window_jitter + 1))
            max_start = max(1, total - self.clip_len + 1)
            start = max(1, min(max_start, start + shift))

        rel_indices = sample_frame_indices(
            self.clip_len,
            self.num_frames,
            jitter=self.is_train,
            rng=rng,
        )
        imgs = []
        for r in rel_indices:
            fnum = min(total, start + int(r))
            p = frames_dir / f"{fnum:04d}.jpg"
            imgs.append(read_image(str(p), mode=ImageReadMode.RGB))
        clip = torch.stack(imgs, dim=0)  # (T, C, H, W) uint8
        return {
            "clip": clip,
            "label": int(row["label"]),
            "behavior_id": int(row["behavior_id"]),
            "clip_id": row["clip_id"],
            "video_id": row["video_id"],
        }


class TestClipDataset(Dataset):
    """Loads 30-frame 1s clips from test sequence folders."""

    def __init__(self, test_df: pd.DataFrame, num_frames: int = 8) -> None:
        self.df = test_df.reset_index(drop=True)
        self.num_frames = int(num_frames)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        files = row["frame_files"]
        rel_indices = sample_frame_indices(len(files), self.num_frames, jitter=False)
        imgs = [read_image(files[int(r)], mode=ImageReadMode.RGB) for r in rel_indices]
        clip = torch.stack(imgs, dim=0)
        return {"clip": clip, "id": row["id"]}


class PreExtractedFrameDataset(Dataset):
    """Loads sampled frames directly from disk for fast batched frozen feature extraction."""

    def __init__(self, frame_paths: list[str]) -> None:
        self.frame_paths = frame_paths

    def __len__(self) -> int:
        return len(self.frame_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return read_image(self.frame_paths[idx], mode=ImageReadMode.RGB)


def preprocess_clips_on_gpu(
    clips: torch.Tensor,
    target_hw: tuple[int, int],
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
    is_train: bool = False,
    center_crop_square: bool = False,
    hflip_prob: float = 0.0,
) -> torch.Tensor:
    """
    Convert uint8 (B, T, C, H, W) clips to normalized float32/bf16 tensor on GPU.
    Applies mild clip-consistent spatial/color augmentation when is_train=True.
    """
    b, t, c, h, w = clips.shape
    x = clips.to(dtype=torch.float32) / 255.0

    if center_crop_square and h != w:
        side = min(h, w)
        if is_train:
            max_off = (w - side) if w > h else (h - side)
            # Clip-consistent crop offset per batch item
            offs = torch.randint(0, max(1, max_off + 1), (b,), device=x.device)
            cropped = []
            for i in range(b):
                o = int(offs[i].item())
                if w > h:
                    cropped.append(x[i, :, :, :, o : o + side])
                else:
                    cropped.append(x[i, :, :, o : o + side, :])
            x = torch.stack(cropped, dim=0)
        else:
            top = (h - side) // 2
            left = (w - side) // 2
            x = x[:, :, :, top : top + side, left : left + side]

    if is_train and hflip_prob > 0.0:
        flip_mask = (torch.rand((b, 1, 1, 1, 1), device=x.device) < hflip_prob)
        x = torch.where(flip_mask, torch.flip(x, dims=[-1]), x)

    if is_train:
        # Clip-consistent mild brightness/contrast jitter (+/- 12%)
        bright = 1.0 + (torch.rand((b, 1, 1, 1, 1), device=x.device) - 0.5) * 0.24
        contrast = 1.0 + (torch.rand((b, 1, 1, 1, 1), device=x.device) - 0.5) * 0.24
        mean_l = x.mean(dim=(-2, -1), keepdim=True)
        x = ((x - mean_l) * contrast + mean_l) * bright
        x = x.clamp(0.0, 1.0)

    x_flat = x.reshape(b * t, c, x.shape[-2], x.shape[-1])
    if (x_flat.shape[-2], x_flat.shape[-1]) != target_hw:
        x_flat = F.interpolate(x_flat, size=target_hw, mode="bilinear", align_corners=False, antialias=True)

    mean_t = torch.tensor(mean, device=x.device, dtype=x_flat.dtype).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=x.device, dtype=x_flat.dtype).view(1, 3, 1, 1)
    x_flat = (x_flat - mean_t) / std_t
    return x_flat.reshape(b, t, c, target_hw[0], target_hw[1])
