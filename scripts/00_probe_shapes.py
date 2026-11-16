"""Probe exact DINOv3 (timm) and V-JEPA 2 (transformers) shapes and module names on GPU."""

import timm
import torch
from transformers import AutoVideoProcessor, VJEPA2ForVideoClassification, VJEPA2Model


def main() -> None:
    device = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    for name in [
        "vit_small_patch16_dinov3.lvd1689m",
        "vit_base_patch16_dinov3.lvd1689m",
        "vit_large_patch16_dinov3.lvd1689m",
        "vit_huge_plus_patch16_dinov3.lvd1689m",
    ]:
        try:
            m = timm.create_model(name, pretrained=True, num_classes=0).to(device).eval()
            cfg = timm.data.resolve_model_data_config(m)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y1 = m(torch.randn(2, 3, 224, 224, device=device))
                y2 = m(torch.randn(2, 3, 256, 448, device=device))
                f2 = m.forward_features(torch.randn(2, 3, 256, 448, device=device))
            print(
                f"[OK] {name}: params={sum(p.numel() for p in m.parameters())/1e6:.1f}M "
                f"blocks={len(m.blocks)} prefix_tokens={getattr(m, 'num_prefix_tokens', None)} "
                f"sq={tuple(y1.shape)} wide={tuple(y2.shape)} feat_wide={tuple(f2.shape)} "
                f"mean={cfg['mean']} std={cfg['std']}",
                flush=True,
            )
            if "base" in name:
                linears = sorted({n.split(".")[-1] for n, mod in m.named_modules() if isinstance(mod, torch.nn.Linear)})
                block_linears = sorted({n for n, mod in m.blocks[0].named_modules() if isinstance(mod, torch.nn.Linear)})
                print(f"  Linear leaf names: {linears}, block[0] linears: {block_linears}", flush=True)
            del m
            torch.cuda.empty_cache()
        except Exception as exc:
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}", flush=True)

    for vid in ["facebook/vjepa2-vitl-fpc16-256-ssv2", "facebook/vjepa2-vitl-fpc64-256"]:
        try:
            vproc = AutoVideoProcessor.from_pretrained(vid, local_files_only=True)
            print(
                f"\nVJEPA2 proc {vid}: crop_size={getattr(vproc, 'crop_size', None)} "
                f"mean={getattr(vproc, 'image_mean', None)} std={getattr(vproc, 'image_std', None)}",
                flush=True,
            )
            if "ssv2" in vid:
                vmdl = VJEPA2ForVideoClassification.from_pretrained(
                    vid, num_labels=2, ignore_mismatched_sizes=True, dtype=torch.bfloat16, local_files_only=True
                ).to(device).eval()
                with torch.no_grad():
                    out = vmdl(pixel_values_videos=torch.randn(1, 16, 3, 256, 256, device=device, dtype=torch.bfloat16))
                print(f"  [OK] VJEPA2ForVideoClassification logits={tuple(out.logits.shape)} fpc={vmdl.config.frames_per_clip}", flush=True)
            else:
                vmdl = VJEPA2Model.from_pretrained(vid, dtype=torch.bfloat16, local_files_only=True).to(device).eval()
                with torch.no_grad():
                    out = vmdl(pixel_values_videos=torch.randn(1, 16, 3, 256, 256, device=device, dtype=torch.bfloat16))
                print(f"  [OK] VJEPA2Model last_hidden_state={tuple(out.last_hidden_state.shape)} fpc={vmdl.config.frames_per_clip}", flush=True)
            linears = sorted({n.split(".")[-1] for n, mod in vmdl.named_modules() if isinstance(mod, torch.nn.Linear)})
            print(f"  VJEPA2 linear leaf names: {linears}", flush=True)
            del vmdl
            torch.cuda.empty_cache()
        except Exception as exc:
            print(f"[FAIL] {vid}: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
