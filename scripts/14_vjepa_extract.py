"""Frozen V-JEPA 2 ViT-g (facebook/vjepa2-vitg-fpc64-384) per-second embeddings for all dev windows and test windows.

For each 1 s window (30 frames) we sample 16 frames (linspace), run the frozen encoder and keep, per mode:
  mean  : (D,)   mean over all last-layer tokens
  tmean : (8, D) per-tubelet (time step) mean over spatial tokens
Modes: sq384 = full frame squashed to 384x384 (in-distribution square RoPE grid);
       rect  = native aspect 352x624 (22x39 patch grid; HF RoPE patched for a rectangular grid).
Outputs (vjepa_data/): train_{mode}_{mean,tmean}.npy in campaign windows.csv row order, test_{mode}_*.npy in
sample_submission order, plus ids. Not part of the sealed campaign.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.runtime_env import configure_threads, worker_init_fn  # noqa: E402

configure_threads(1)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from torchvision.io import ImageReadMode, read_image  # noqa: E402
from transformers import VJEPA2Model  # noqa: E402
from transformers.models.vjepa2 import modeling_vjepa2 as mv  # noqa: E402

from src.folds import build_clip_windows, build_test_index  # noqa: E402

P = Path(__file__).resolve().parent.parent
MODEL = "facebook/vjepa2-vitg-fpc64-384"
NF = 16
MODES = {"sq384": (384, 384), "rect": (352, 624)}
OUT = P / "vjepa_data"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)


def _pos_ids(self, x, masks=None):  # rectangular-grid RoPE positions (gh x gw per frame)
    ids = torch.arange(x.size(1), device=x.device) if masks is None else masks.unsqueeze(1).repeat(1, self.num_attention_heads, 1)
    tpf = self.gh * self.gw
    f = ids // tpf
    r = ids - f * tpf
    h = r // self.gw
    return f, h, r - h * self.gw


mv.VJEPA2RopeAttention.get_position_ids = _pos_ids


def set_grid(model, hw):
    for m in model.modules():
        if isinstance(m, mv.VJEPA2RopeAttention):
            m.gh, m.gw = hw[0] // 16, hw[1] // 16


class Clips(Dataset):
    def __init__(self, items):
        self.items = items  # list of lists of 16 frame paths

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return torch.stack([read_image(p, mode=ImageReadMode.RGB) for p in self.items[i]])


def main():
    OUT.mkdir(exist_ok=True)
    w = pd.read_csv(P / "campaign_data/windows.csv")
    folds = pd.read_csv(P / "artifacts/folds.csv")
    folds["frames_dir"] = [str(P / d) for d in folds.frames_dir]
    va = build_clip_windows(folds, clip_len=30, stride=30, include_tail=False).set_index("clip_id").loc[w.clip_id]
    rel = np.linspace(0, 29, NF).astype(int)
    tr_items = [[f"{r.frames_dir}/{min(int(r.total_frames), int(r.start_frame) + int(k)):04d}.jpg" for k in rel] for r in va.itertuples()]
    te = build_test_index()
    te_items = []
    for files in te.frame_files:
        idx = np.linspace(0, len(files) - 1, NF).astype(int)
        te_items.append([files[i] for i in idx])
    sets = {"train": tr_items, "test": te_items}
    if len(sys.argv) > 1 and sys.argv[1] == "smoke":
        sets = {"train": tr_items[:16], "test": te_items[:8]}
    dev = "cuda"
    model = VJEPA2Model.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map=dev, attn_implementation="sdpa").eval()
    log = {"model": MODEL, "nf": NF, "modes": MODES, "n_train": len(sets["train"]), "n_test": len(sets["test"])}
    mean, std = MEAN.to(dev), STD.to(dev)
    for split, items in sets.items():
        dl = DataLoader(Clips(items), batch_size=4, shuffle=False, num_workers=3, worker_init_fn=worker_init_fn)
        acc = {m: ([], []) for m in MODES}
        t0 = time.time()
        for bi, clip in enumerate(dl):
            x = clip.to(dev).float().div_(255)  # (B,T,C,H,W)
            b, t = x.shape[:2]
            for m, hw in MODES.items():
                y = F.interpolate(x.flatten(0, 1), size=hw, mode="bilinear", antialias=True, align_corners=False).view(b, t, 3, *hw)
                y = ((y - mean) / std).to(torch.bfloat16)
                set_grid(model, hw)
                with torch.no_grad():
                    h = model(pixel_values_videos=y, skip_predictor=True).last_hidden_state.float()  # (B, 8*gh*gw, D)
                h = h.view(b, NF // 2, -1, h.shape[-1])
                acc[m][0].append(h.mean((1, 2)).cpu().numpy().astype(np.float16))
                acc[m][1].append(h.mean(2).cpu().numpy().astype(np.float16))
            if bi % 100 == 0:
                print(f"{split} batch {bi}/{len(dl)} {time.time() - t0:.0f}s", flush=True)
        for m in MODES:
            np.save(OUT / f"{split}_{m}_mean.npy", np.concatenate(acc[m][0]))
            np.save(OUT / f"{split}_{m}_tmean.npy", np.concatenate(acc[m][1]))
        log[f"{split}_seconds"] = time.time() - t0
    pd.Series(w.clip_id[: len(sets["train"])]).to_csv(OUT / "train_ids.csv", index=False)
    pd.Series(te.id[: len(sets["test"])]).to_csv(OUT / "test_ids.csv", index=False)
    (OUT / "extract_log.json").write_text(json.dumps(log, indent=1))
    print("DONE", log, flush=True)


if __name__ == "__main__":
    main()
