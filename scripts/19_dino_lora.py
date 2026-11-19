"""DINOv3 (any timm size, default ViT-7B) + LoRA on the last K blocks + attention-pool temporal head, 5-fold subject CV.

Mirrors campaign family `lora` (target video_sec6 + behaviour aux, final epoch, prob = 0.5*sigmoid + 0.5*P(cheat behaviours))
but also predicts the test windows with every fold model. Per-fold resumable; prints each fold's result as base64 so a
remote log carries it back. Not part of the sealed campaign.

Usage: 19_dino_lora.py TAG [--backbone vit_7b_patch16_dinov3.lvd1689m] [--smoke] [--epochs 2] [--frames 8] [--k 8] [--bs 8]
"""
from __future__ import annotations

import argparse
import base64
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.runtime_env import configure_threads, worker_init_fn  # noqa: E402

configure_threads(1)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import timm  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.dataset import TestClipDataset, TrainClipDataset, preprocess_clips_on_gpu  # noqa: E402
from src.folds import build_clip_windows, build_test_index  # noqa: E402
from src.heads import TemporalClassifier  # noqa: E402

P = Path(__file__).resolve().parent.parent
HW = (256, 448)
_BB_CACHE = {}


def load_backbone(name):
    if name not in _BB_CACHE:  # pretrained weights loaded once (CPU, bf16); each fold gets a fresh GPU copy
        bb = timm.create_model(name, pretrained=True, num_classes=0)
        _BB_CACHE[name] = {k: v.to(torch.bfloat16) for k, v in bb.state_dict().items()}
        del bb
        gc.collect()
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("cuda"):  # built on GPU (non-persistent RoPE buffers initialised normally), then weights copied in
            bb = timm.create_model(name, pretrained=False, num_classes=0)
    finally:
        torch.set_default_dtype(prev)
    bb.load_state_dict(_BB_CACHE[name], strict=True)
    return bb


class Net(nn.Module):
    def __init__(self, a):
        super().__init__()
        bb = load_backbone(a.backbone)
        for q in bb.parameters():
            q.requires_grad = False
        nb = len(bb.blocks)
        self.prefix = int(getattr(bb, "num_prefix_tokens", 5))
        tm = [f"blocks.{i}.{s}" for i in range(nb - a.k, nb) for s in ("attn.qkv", "attn.proj", "mlp.fc1_g", "mlp.fc1_x", "mlp.fc2", "mlp.fc1")]
        tm = [t for t in tm if t in dict(bb.named_modules())]
        self.backbone = get_peft_model(bb, LoraConfig(r=16, lora_alpha=32, target_modules=tm, lora_dropout=0.1, bias="none"))
        self.head = TemporalClassifier(in_dim=bb.num_features * 2, head_type="attn_pool", hidden_dim=256, num_frames=a.frames,
                                       dropout=0.35).cuda()

    def forward(self, x):
        b, t = x.shape[:2]
        tok = self.backbone.forward_features(x.flatten(0, 1))
        seq = torch.cat([tok[:, 0], tok[:, self.prefix:].mean(1)], -1).view(b, t, -1).float()
        return self.head(seq)


def predict(net, loader, mean, std, key):
    net.eval()
    out, ids = [], []
    with torch.no_grad():
        for b in loader:
            x = preprocess_clips_on_gpu(b["clip"].cuda(), HW, mean=mean, std=std, is_train=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lb, lbeh = net(x)
            pr = 0.5 * torch.sigmoid(lb.float()) + 0.5 * torch.softmax(lbeh.float(), -1)[:, 4:].sum(-1)
            out.append(pr.cpu().numpy())
            ids += list(b[key])
    return np.concatenate(out), ids


def emit(tag, f, path):
    print(f"FOLDRESULT {tag} {f} {base64.b64encode(path.read_bytes()).decode()}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--backbone", default="vit_7b_patch16_dinov3.lvd1689m")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lora-lr", type=float, default=6e-5)
    ap.add_argument("--head-lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    out = P / "lora_runs" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # DINOv3 LVD-1689M uses ImageNet statistics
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
        fp = out / f"fold{f}.npz"
        if fp.exists():
            z = np.load(fp)
            oof.loc[z["va_ids"]] = z["va_prob"]
            te_probs.append(z["te_prob"])
            continue
        tr = build_clip_windows(folds[folds.fold != f], clip_len=30, stride=30, include_tail=True)
        tr = tr[tr.sec_idx >= 6].reset_index(drop=True)
        va = build_clip_windows(folds[folds.fold == f], clip_len=30, stride=30, include_tail=False)
        if a.smoke:
            tr, va = tr.sample(n=4 * a.bs, random_state=0), va.iloc[:16]
        tl = DataLoader(TrainClipDataset(tr, num_frames=a.frames, is_train=True, random_window_jitter=8, seed=a.seed + 100 * f),
                        batch_size=a.bs, shuffle=True, num_workers=4, worker_init_fn=worker_init_fn, drop_last=True)
        vl = DataLoader(TrainClipDataset(va, num_frames=a.frames, is_train=False), batch_size=a.bs, num_workers=4,
                        worker_init_fn=worker_init_fn)
        net = Net(a)
        lp = [q for n, q in net.named_parameters() if q.requires_grad and n.startswith("backbone.")]
        hp = [q for n, q in net.named_parameters() if q.requires_grad and not n.startswith("backbone.")]
        if f == a.folds[0]:
            print(f"[{a.tag}] {a.backbone} lora {sum(q.numel() for q in lp)/1e6:.1f}M head {sum(q.numel() for q in hp)/1e6:.1f}M "
                  f"tr={len(tr)} va={len(va)} te={len(te)} frames={a.frames} bs={a.bs}", flush=True)
        opt = torch.optim.AdamW([{"params": lp, "lr": a.lora_lr, "weight_decay": 1e-2},
                                 {"params": hp, "lr": a.head_lr, "weight_decay": 2e-2}])
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lora_lr, a.head_lr], total_steps=a.epochs * len(tl), pct_start=0.15)
        for ep in range(a.epochs):
            net.train()
            t0, tot = time.time(), 0.0
            for i, b in enumerate(tl):
                x = preprocess_clips_on_gpu(b["clip"].cuda(), HW, mean=mean, std=std, is_train=True, hflip_prob=0.5)
                yb, yh = b["label"].cuda().float(), b["behavior_id"].cuda().long()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lb, lbeh = net(x)
                loss = F.binary_cross_entropy_with_logits(lb.float(), yb) + 0.5 * F.cross_entropy(lbeh.float(), yh, label_smoothing=0.05)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(lp + hp, 1.0)
                opt.step()
                sched.step()
                tot += float(loss.detach())
                if i % 50 == 0:
                    print(f"[{a.tag}] fold {f} ep {ep+1} it {i}/{len(tl)} loss {tot/(i+1):.4f} {time.time()-t0:.0f}s "
                          f"vram {torch.cuda.max_memory_allocated()/2**30:.1f}G", flush=True)
            log.append({"fold": f, "epoch": ep + 1, "loss": tot / max(1, len(tl)), "seconds": time.time() - t0})
            (out / "train_log.json").write_text(json.dumps(log))
        vp, vids = predict(net, vl, mean, std, "clip_id")
        tp, _ = predict(net, te_dl, mean, std, "id")
        np.savez_compressed(fp, va_ids=np.array(vids), va_prob=vp.astype(np.float32), te_prob=tp.astype(np.float32))
        emit(a.tag, f, fp)
        oof.loc[vids] = vp
        te_probs.append(tp)
        print(f"[{a.tag}] fold {f} done", flush=True)
        del net, opt
        gc.collect()
        torch.cuda.empty_cache()
    if a.smoke:
        print(f"SMOKE OK {a.tag}", flush=True)
        return
    assert not oof.isna().any(), "incomplete OOF"
    pd.DataFrame({"clip_id": w.clip_id, "prob": oof.loc[w.clip_id].to_numpy()}).to_csv(out / "oof.csv", index=False)
    pd.DataFrame({"id": te.id, "prob": np.mean(te_probs, 0)}).to_csv(out / "test_probs.csv", index=False)
    print(f"DONE {a.tag}", flush=True)


if __name__ == "__main__":
    main()
