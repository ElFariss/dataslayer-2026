"""V-JEPA 2 ViT-g (SSv2 attentive-probe checkpoint) + LoRA on the last K encoder layers, 5-fold subject CV.

Same folds / windows as campaign ds4-seq-01. Training target = video label on windows with sec >= 6 (as the best
campaign LoRA, target video_sec6) + 8-way behaviour aux; final epoch kept (no validation-based selection).
Native-aspect input (rectangular RoPE grid patch). Writes OOF probs in windows.csv order, fold-mean test probs in
sample_submission order, per-fold LoRA/head weights. Not part of the sealed campaign.

Usage: 17_vjepa_lora.py TAG [--smoke] [--epochs 2] [--frames 16] [--hw 256 448] [--k 8] [--bs 8]
"""
from __future__ import annotations

import argparse
import base64
import gc
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.runtime_env import configure_threads, worker_init_fn  # noqa: E402

configure_threads(1)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from transformers import VJEPA2ForVideoClassification  # noqa: E402
from transformers.models.vjepa2 import modeling_vjepa2 as mv  # noqa: E402

from src.dataset import IMAGENET_MEAN, IMAGENET_STD, TestClipDataset, TrainClipDataset, preprocess_clips_on_gpu  # noqa: E402
from src.folds import build_clip_windows, build_test_index  # noqa: E402

P = Path(__file__).resolve().parent.parent
MODEL = "facebook/vjepa2-vitg-fpc64-384-ssv2"


def _pos_ids(self, x, masks=None):  # rectangular-grid RoPE positions
    gh, gw = getattr(self, "gh", self.grid_size), getattr(self, "gw", self.grid_size)
    ids = torch.arange(x.size(1), device=x.device) if masks is None else masks.unsqueeze(1).repeat(1, self.num_attention_heads, 1)
    tpf = gh * gw
    f = ids // tpf
    r = ids - f * tpf
    h = r // gw
    return f, h, r - h * gw


mv.VJEPA2RopeAttention.get_position_ids = _pos_ids


class Net(nn.Module):
    def __init__(self, k, hw):
        super().__init__()
        base = VJEPA2ForVideoClassification.from_pretrained(MODEL, torch_dtype=torch.float32, device_map="cuda",
                                                            local_files_only=True, attn_implementation="sdpa")
        self.enc, self.pooler = base.vjepa2, base.pooler
        d = int(base.config.hidden_size)
        del base.classifier
        for m in self.enc.modules():
            if isinstance(m, mv.VJEPA2RopeAttention):
                m.gh, m.gw = hw[0] // 16, hw[1] // 16
        for q in self.enc.parameters():
            q.requires_grad = False
        nl = len(self.enc.encoder.layer)
        tm = [f"encoder.layer.{i}.{s}" for i in range(nl - k, nl) for s in
              ("attention.query", "attention.key", "attention.value", "attention.proj", "mlp.fc1", "mlp.fc2")]
        self.enc = get_peft_model(self.enc, LoraConfig(r=16, lora_alpha=32, target_modules=tm, lora_dropout=0.1, bias="none"))
        self.norm = nn.LayerNorm(d)
        self.head_bin = nn.Sequential(nn.Dropout(0.35), nn.Linear(d, 1))
        self.head_beh = nn.Sequential(nn.Dropout(0.35), nn.Linear(d, 8))

    def forward(self, x):
        h = self.enc(pixel_values_videos=x, skip_predictor=True).last_hidden_state
        z = self.norm(self.pooler(h))
        return self.head_bin(z).squeeze(-1), self.head_beh(z)


def predict(net, loader, hw, key):
    net.eval()
    out, ids = [], []
    with torch.no_grad():
        for b in loader:
            x = preprocess_clips_on_gpu(b["clip"].cuda(), hw, mean=IMAGENET_MEAN, std=IMAGENET_STD, is_train=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lb, lbeh = net(x)
                pr = 0.5 * torch.sigmoid(lb) + 0.5 * torch.softmax(lbeh.float(), -1)[:, 4:].sum(-1)
            out.append(pr.float().cpu().numpy())
            ids += list(b[key])
    return np.concatenate(out), ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--hw", type=int, nargs=2, default=[256, 448])
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lora-lr", type=float, default=6e-5)
    ap.add_argument("--head-lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    hw = tuple(a.hw)
    out = P / "vjepa_runs" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    w = pd.read_csv(P / "campaign_data/windows.csv")
    folds = pd.read_csv(P / "artifacts/folds.csv")
    folds["frames_dir"] = [str(P / d) for d in folds.frames_dir]
    te = build_test_index()
    if a.smoke:
        te = te.iloc[:16]
    te_dl = DataLoader(TestClipDataset(te, num_frames=a.frames), batch_size=a.bs, num_workers=4, worker_init_fn=worker_init_fn)
    log, te_probs = [], []
    oof = pd.Series(np.nan, index=w.clip_id)
    for f in a.folds:
        if (out / f"fold{f}.npz").exists():  # resume
            z = np.load(out / f"fold{f}.npz")
            oof.loc[z["va_ids"]] = z["va_prob"]
            te_probs.append(z["te_prob"])
            continue
        tr = build_clip_windows(folds[folds.fold != f], clip_len=30, stride=30, include_tail=True)
        tr = tr[tr.sec_idx >= 6].reset_index(drop=True)
        va = build_clip_windows(folds[folds.fold == f], clip_len=30, stride=30, include_tail=False)
        if a.smoke:
            tr, va = tr.sample(n=32, random_state=0), va.iloc[:16]
        tl = DataLoader(TrainClipDataset(tr, num_frames=a.frames, is_train=True, random_window_jitter=8, seed=a.seed + 100 * f),
                        batch_size=a.bs, shuffle=True, num_workers=4, worker_init_fn=worker_init_fn, drop_last=True)
        vl = DataLoader(TrainClipDataset(va, num_frames=a.frames, is_train=False), batch_size=a.bs, num_workers=4,
                        worker_init_fn=worker_init_fn)
        net = Net(a.k, hw)
        net.cuda()
        # LoRA adapters and the pretrained SSv2 attentive pooler use the small LR; the fresh heads use head LR
        lp = [q for n, q in net.named_parameters() if q.requires_grad and n.startswith(("enc.", "pooler."))]
        hp = [q for n, q in net.named_parameters() if q.requires_grad and not n.startswith(("enc.", "pooler."))]
        if f == a.folds[0]:
            print(f"trainable lora+pooler {sum(q.numel() for q in lp)/1e6:.1f}M heads {sum(q.numel() for q in hp)/1e6:.1f}M "
                  f"tr={len(tr)} va={len(va)} hw={hw} frames={a.frames}", flush=True)
        opt = torch.optim.AdamW([{"params": lp, "lr": a.lora_lr, "weight_decay": 1e-2},
                                 {"params": hp, "lr": a.head_lr, "weight_decay": 2e-2}])
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lora_lr, a.head_lr], total_steps=a.epochs * len(tl), pct_start=0.15)
        for ep in range(a.epochs):
            net.train()
            t0, tot = time.time(), 0.0
            for i, b in enumerate(tl):
                x = preprocess_clips_on_gpu(b["clip"].cuda(), hw, mean=IMAGENET_MEAN, std=IMAGENET_STD, is_train=True, hflip_prob=0.5)
                yb, yh = b["label"].cuda().float(), b["behavior_id"].cuda().long()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lb, lbeh = net(x)
                    loss = F.binary_cross_entropy_with_logits(lb.float(), yb) + 0.5 * F.cross_entropy(lbeh.float(), yh, label_smoothing=0.05)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([q for g in opt.param_groups for q in g["params"]], 1.0)
                opt.step()
                sched.step()
                tot += float(loss.detach())
                if i % 50 == 0:
                    print(f"fold {f} ep {ep+1} it {i}/{len(tl)} loss {tot/(i+1):.4f} {time.time()-t0:.0f}s "
                          f"vram {torch.cuda.max_memory_allocated()/2**30:.1f}G", flush=True)
            log.append({"fold": f, "epoch": ep + 1, "loss": tot / max(1, len(tl)), "seconds": time.time() - t0})
            (out / "train_log.json").write_text(json.dumps(log))
        vp, vids = predict(net, vl, hw, "clip_id")
        tp, _ = predict(net, te_dl, hw, "id")
        np.savez_compressed(out / f"fold{f}.npz", va_ids=np.array(vids), va_prob=vp.astype(np.float32), te_prob=tp.astype(np.float32))
        print(f"FOLDRESULT {a.tag} {f} {base64.b64encode((out / f'fold{f}.npz').read_bytes()).decode()}", flush=True)
        state = {k: v.detach().cpu() for k, v in net.state_dict().items() if "lora" in k or not k.startswith("enc.")}
        torch.save({"state": state, "args": vars(a)}, out / f"weights_fold{f}.pt")
        oof.loc[vids] = vp
        te_probs.append(tp)
        print(f"fold {f} done", flush=True)
        del net, opt, state
        gc.collect()
        torch.cuda.empty_cache()
    if a.smoke:
        print(f"SMOKE OK {a.tag}", flush=True)
        return
    assert not oof.isna().any(), "incomplete OOF"
    pd.DataFrame({"clip_id": w.clip_id, "prob": oof.loc[w.clip_id].to_numpy()}).to_csv(out / "oof.csv", index=False)
    pd.DataFrame({"id": te.id, "prob": np.mean(te_probs, 0)}).to_csv(out / "test_probs.csv", index=False)
    (out / "DONE").write_text("ok")
    print(f"DONE {a.tag}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    main()
