"""Fine-tuned V-JEPA 2 ViT-g features from the per-fold LoRA weights of run vjg_lora3_rect_s22 (3-fold, 352x624, 16 frames).

Train windows: each window is encoded by the fold model that did NOT train on its subject (fold3 == k  ->  model k), so the
features are out-of-fold. Test windows: encoded by all 3 fold models (kept separately).
Per window: tmean (8 x 1408, per-tubelet spatial mean of the last hidden state), pooled (1408, SSv2 pooler + norm), prob.
Run inside the unpacked bundle root (contains src/, scripts/17_vjepa_lora.py, artifacts/folds.csv with the 3-fold split).
Usage: 28_ft_vjepa_feats.py BUNDLE_ROOT WINDOWS_CSV OUT_DIR [--bs 4]
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("windows")
    ap.add_argument("out")
    ap.add_argument("--bs", type=int, default=4)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("vl", root / "scripts/17_vjepa_lora.py")
    vl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vl)  # patches V-JEPA RoPE for rectangular grids
    from torch.utils.data import DataLoader
    from src.dataset import IMAGENET_MEAN, IMAGENET_STD, TestClipDataset, TrainClipDataset, preprocess_clips_on_gpu
    from src.folds import build_clip_windows, build_test_index
    from src.runtime_env import worker_init_fn
    hw = (352, 624)
    w = pd.read_csv(a.windows)
    folds = pd.read_csv(root / "artifacts/folds.csv")
    folds["frames_dir"] = [str(root / d) for d in folds.frames_dir]
    te = build_test_index()
    run = root / "vjepa_runs/vjg_lora3_rect_s22"

    def encode(net, loader, key):
        tm, pl, pr, ids = [], [], [], []
        net.eval()
        with torch.no_grad():
            for b in loader:
                x = preprocess_clips_on_gpu(b["clip"].cuda(), hw, mean=IMAGENET_MEAN, std=IMAGENET_STD, is_train=False)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = net.enc(pixel_values_videos=x, skip_predictor=True).last_hidden_state
                    z = net.norm(net.pooler(h))
                    lb, lbeh = net.head_bin(z).squeeze(-1), net.head_beh(z)
                B = h.shape[0]
                tm.append(h.float().view(B, 8, -1, h.shape[-1]).mean(2).cpu().numpy().astype(np.float16))
                pl.append(z.float().cpu().numpy().astype(np.float16))
                pr.append((0.5 * torch.sigmoid(lb.float()) + 0.5 * torch.softmax(lbeh.float(), -1)[:, 4:].sum(-1)).cpu().numpy())
                ids += list(b[key])
        return np.concatenate(tm), np.concatenate(pl), np.concatenate(pr), ids

    tr_tm = np.zeros((len(w), 8, 1408), np.float16)
    tr_pl = np.zeros((len(w), 1408), np.float16)
    tr_pr = np.zeros(len(w))
    pos = pd.Series(np.arange(len(w)), index=w.clip_id)
    t0 = time.time()
    for k in range(3):
        net = vl.Net(8, hw)
        st = torch.load(run / f"weights_fold{k}.pt", map_location="cpu", weights_only=False)["state"]
        missing, unexpected = net.load_state_dict(st, strict=False)
        assert not unexpected and all(("lora" not in m and not m.startswith(("pooler", "norm", "head"))) for m in missing), unexpected
        net.cuda()
        va = build_clip_windows(folds[folds.fold == k], clip_len=30, stride=30, include_tail=False)
        vlod = DataLoader(TrainClipDataset(va, num_frames=16, is_train=False), batch_size=a.bs, num_workers=6, worker_init_fn=worker_init_fn)
        tm, pl, pr, ids = encode(net, vlod, "clip_id")
        r = pos.loc[ids].to_numpy()
        tr_tm[r], tr_pl[r], tr_pr[r] = tm, pl, pr
        print(f"fold {k}: train windows {len(ids)} encoded {time.time() - t0:.0f}s", flush=True)
        tlod = DataLoader(TestClipDataset(te, num_frames=16), batch_size=a.bs, num_workers=6, worker_init_fn=worker_init_fn)
        tm, pl, pr, ids = encode(net, tlod, "id")
        np.savez(out / f"ft_test_{k}.npz", ids=np.array(ids), tmean=tm, pooled=pl, prob=pr)
        print(f"fold {k}: test encoded {time.time() - t0:.0f}s", flush=True)
        del net
        torch.cuda.empty_cache()
    np.savez(out / "ft_train.npz", ids=w.clip_id.to_numpy(), tmean=tr_tm, pooled=tr_pl, prob=tr_pr)
    saved = pd.read_csv(run / "oof.csv").set_index("clip_id").loc[w.clip_id, "prob"].to_numpy()
    print(f"DONE; max |prob - saved OOF| = {np.abs(saved - tr_pr).max():.4f} (bf16 recompute)", flush=True)


if __name__ == "__main__":
    main()
