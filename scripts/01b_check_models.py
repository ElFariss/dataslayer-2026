"""Check and download DINOv3 and V-JEPA 2 model weights on Hugging Face."""

import torch
import transformers
from huggingface_hub import HfApi
from transformers import AutoImageProcessor, AutoModel, AutoVideoProcessor, VJEPA2Model


def main() -> None:
    print(f"torch={torch.__version__}, transformers={transformers.__version__}", flush=True)

    api = HfApi()
    print("\n=== Available facebook/dinov3 repos ===", flush=True)
    for m in api.list_models(author="facebook", search="dinov3", limit=30):
        print(f"  {m.id}", flush=True)

    print("\n=== Available facebook/vjepa2 repos ===", flush=True)
    for m in api.list_models(author="facebook", search="vjepa2", limit=30):
        print(f"  {m.id}", flush=True)

    dinov3_candidates = [
        "facebook/dinov3-vits16-pretrain-lvd1689m",
        "facebook/dinov3-vitb16-pretrain-lvd1689m",
        "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "facebook/dinov3-vith16plus-pretrain-lvd1689m",
    ]
    print("\n=== Testing DINOv3 download & load ===", flush=True)
    for model_id in dinov3_candidates:
        try:
            proc = AutoImageProcessor.from_pretrained(model_id)
            mdl = AutoModel.from_pretrained(model_id, torch_dtype=torch.bfloat16)
            print(f"  [OK] {model_id}: {mdl.__class__.__name__}, params={sum(p.numel() for p in mdl.parameters())/1e6:.1f}M, hidden={mdl.config.hidden_size}", flush=True)
            del mdl
        except Exception as exc:
            print(f"  [FAIL] {model_id}: {type(exc).__name__}: {exc}", flush=True)

    vjepa_candidates = [
        "facebook/vjepa2-vitl-fpc64-256",
        "facebook/vjepa2-vitl-fpc16-256-ssv2",
    ]
    print("\n=== Testing V-JEPA 2 download & load ===", flush=True)
    for model_id in vjepa_candidates:
        try:
            vproc = AutoVideoProcessor.from_pretrained(model_id)
            vmdl = VJEPA2Model.from_pretrained(model_id, torch_dtype=torch.bfloat16)
            print(f"  [OK] {model_id}: {vmdl.__class__.__name__}, params={sum(p.numel() for p in vmdl.parameters())/1e6:.1f}M, hidden={vmdl.config.hidden_size}, frames_per_clip={getattr(vmdl.config, 'frames_per_clip', None)}", flush=True)
            del vmdl
        except Exception as exc:
            print(f"  [FAIL] {model_id}: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
