"""Download Data Slayer 4.0 competition files and verify DINOv3 / V-JEPA 2 weights."""

import json
import os
from pathlib import Path

import kagglehub
import torch
import transformers
import timm
import peft
from huggingface_hub import HfApi
from transformers import AutoImageProcessor, AutoModel, AutoVideoProcessor, VJEPA2Model


def main() -> None:
    print(f"torch={torch.__version__}, cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"device={torch.cuda.get_device_name(0)}, vram_gb={torch.cuda.get_device_properties(0).total_memory / 1e9:.2f}")
    print(f"transformers={transformers.__version__}, timm={timm.__version__}, peft={peft.__version__}, kagglehub={kagglehub.__version__}")

    # 1. Download competition dataset
    print("\n=== Downloading data-slayer-4 via kagglehub ===")
    comp_path = Path(kagglehub.competition_download("data-slayer-4"))
    print(f"Competition dataset path: {comp_path}")

    # Inspect directory tree (top 3 levels + counts)
    for root, dirs, files in os.walk(comp_path):
        rel = Path(root).relative_to(comp_path)
        depth = 0 if rel == Path(".") else len(rel.parts)
        if depth <= 2:
            print(f"  [dir depth={depth}] {rel} -> {len(dirs)} subdirs, {len(files)} files")
            if depth <= 1 and files:
                print(f"    sample files: {sorted(files)[:8]}")
        if depth >= 2:
            dirs[:] = []

    # Check sample_submission.csv if present
    sub_candidates = list(comp_path.rglob("*submission*.csv"))
    for sub in sub_candidates:
        print(f"\nFound submission file: {sub} ({sub.stat().st_size} bytes)")
        with open(sub, "r", encoding="utf-8", errors="replace") as f:
            lines = [f.readline().rstrip("\n") for _ in range(10)]
        for i, line in enumerate(lines):
            if line:
                print(f"  line {i}: {line}")

    # 2. Check DINOv3 availability and download
    print("\n=== Checking DINOv3 models ===")
    dinov3_candidates = [
        "facebook/dinov3-vitb16-pretrain-lvd1689m",
        "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "facebook/dinov3-vits16-pretrain-lvd1689m",
    ]
    for model_id in dinov3_candidates:
        try:
            proc = AutoImageProcessor.from_pretrained(model_id)
            mdl = AutoModel.from_pretrained(model_id, torch_dtype=torch.bfloat16)
            print(f"  [OK] {model_id}: class={mdl.__class__.__name__}, params={sum(p.numel() for p in mdl.parameters())/1e6:.1f}M, size={getattr(proc, 'size', None)}")
            del mdl
        except Exception as exc:
            print(f"  [FAIL] {model_id}: {type(exc).__name__}: {exc}")

    # 3. Discover and check V-JEPA 2 models
    print("\n=== Discovering V-JEPA 2 models on HF ===")
    api = HfApi()
    try:
        vjepa_models = list(api.list_models(author="facebook", search="vjepa2", limit=25))
        for m in vjepa_models:
            print(f"  repo: {m.id} (downloads={m.downloads})")
    except Exception as exc:
        print(f"  list_models failed: {exc}")

    vjepa_candidates = [
        "facebook/vjepa2-vitl-fpc64-256",
        "facebook/vjepa2-vitl-fpc16-256-ssv2",
    ]
    for model_id in vjepa_candidates:
        try:
            vproc = AutoVideoProcessor.from_pretrained(model_id)
            vmdl = VJEPA2Model.from_pretrained(model_id, torch_dtype=torch.bfloat16)
            print(f"  [OK] {model_id}: class={vmdl.__class__.__name__}, params={sum(p.numel() for p in vmdl.parameters())/1e6:.1f}M, config_frames={getattr(vmdl.config, 'frames_per_clip', None)}")
            del vmdl
        except Exception as exc:
            print(f"  [FAIL] {model_id}: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
