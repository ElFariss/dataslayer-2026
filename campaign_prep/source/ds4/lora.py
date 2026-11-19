"""Family `lora`: DINOv3 + LoRA window classifier (adapted from src/exp1_dinov3_lora.py).

Differences from the earlier script: the final epoch is used (no validation-based epoch selection), the training target
can follow the campaign target (cheat AND sec>=7), per-fold trainable weights are retained, and per-window pooled
embeddings of the validation fold are saved for later cross-second models. No test inference is run here.
"""
from __future__ import annotations

import gc
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import decode, write_oof


def run_lora(ctx, w: pd.DataFrame) -> dict:
    from src.runtime_env import configure_threads, worker_init_fn
    configure_threads(1)
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader

    from src.dataset import IMAGENET_MEAN, IMAGENET_STD, TrainClipDataset, preprocess_clips_on_gpu
    from src.folds import build_clip_windows
    from src.heads import TemporalClassifier

    p = ctx.params
    torch.manual_seed(ctx.seed)
    np.random.seed(ctx.seed)
    device = "cuda"
    folds_df = pd.read_csv(ctx.inputs["folds"])
    root = Path(ctx.inputs["frames"]).resolve().parent  # .../project ; frames_dir values are 'data_frames/train/...'
    folds_df["frames_dir"] = [str(root / d) for d in folds_df.frames_dir]
    nf = int(p["num_frames"])
    target_hw = (256, 448)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            with torch.device(device):  # build on GPU: host RAM peak ~4 GB instead of ~7 GB (shared 16 GiB cgroup)
                bb = timm.create_model(p["backbone"], pretrained=True, num_classes=0)
            nb = len(bb.blocks)
            self.prefix = int(getattr(bb, "num_prefix_tokens", 5))
            tm = [f"blocks.{i}.{s}" for i in range(max(0, nb - int(p["lora_k"])), nb)
                  for s in ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")]
            self.backbone = get_peft_model(bb, LoraConfig(r=16, lora_alpha=32, target_modules=tm, lora_dropout=0.1, bias="none"))
            self.head = TemporalClassifier(in_dim=bb.num_features * 2, head_type=p["head"], hidden_dim=256,
                                           num_frames=nf, dropout=0.35)

        def forward(self, x):
            b, t, c, h, ww = x.shape
            tok = self.backbone.forward_features(x.view(b * t, c, h, ww))
            seq = torch.cat([tok[:, 0], tok[:, self.prefix:].mean(1)], -1).view(b, t, -1)
            lb, lbeh = self.head(seq)
            return lb, lbeh, seq.mean(1)

    with torch.device("meta"):
        tmp = timm.create_model(p["backbone"], pretrained=False, num_classes=0)
    cfg = timm.data.resolve_model_data_config(tmp)
    mean = tuple(float(v) for v in cfg.get("mean", IMAGENET_MEAN))
    std = tuple(float(v) for v in cfg.get("std", IMAGENET_STD))
    del tmp

    target = p["target"]
    min_sec = {"video_sec6": 6, "h2_all": 0, "h2_sec4": 4}[target]
    mix_beh = target == "video_sec6" and p["aux_weight"] > 0
    oof = np.full(len(w), np.nan)
    emb_rows = {}
    log = []
    for fold in range(5):
        tr_v = folds_df[folds_df.fold != fold]
        va_v = folds_df[folds_df.fold == fold]
        tr = build_clip_windows(tr_v, clip_len=30, stride=int(p["train_stride"]), include_tail=True)
        tr = tr[tr.sec_idx >= min_sec].reset_index(drop=True)
        if os.environ.get("DS4_SMOKE_MAX_TRAIN"):  # code-path smoke test only; never set in campaigns
            tr = tr.sample(n=min(len(tr), int(os.environ["DS4_SMOKE_MAX_TRAIN"])), random_state=0).reset_index(drop=True)
        if target != "video_sec6":
            tr["beh_target"] = np.where(tr.sec_idx >= 6, tr.behavior_id, -100)
            tr["label"] = ((tr.label == 1) & (tr.sec_idx >= 7)).astype(int)
        else:
            tr["beh_target"] = tr.behavior_id
        tr["behavior_id_orig"] = tr.behavior_id
        tr["behavior_id"] = tr["beh_target"]
        va = build_clip_windows(va_v, clip_len=30, stride=30, include_tail=False)
        pos = pd.Series(np.arange(len(w)), index=w.clip_id)
        if set(va.clip_id) != set(w.clip_id[w.fold == fold]):
            raise ValueError("validation clips do not match frozen windows")
        tr_ds = TrainClipDataset(tr, num_frames=nf, clip_len=30, is_train=True, random_window_jitter=8, seed=ctx.seed + fold * 100)
        va_ds = TrainClipDataset(va, num_frames=nf, clip_len=30, is_train=False)
        bs = int(p["batch_size"])
        tl = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=2, worker_init_fn=worker_init_fn)
        vl = DataLoader(va_ds, batch_size=bs, shuffle=False, num_workers=2, worker_init_fn=worker_init_fn)
        net = Net().to(device)
        lp = [q for n, q in net.named_parameters() if q.requires_grad and "backbone" in n]
        hp = [q for n, q in net.named_parameters() if q.requires_grad and "backbone" not in n]
        opt = torch.optim.AdamW([{"params": lp, "lr": p["lora_lr"], "weight_decay": 1e-2},
                                 {"params": hp, "lr": 3e-4, "weight_decay": 2e-2}])
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[p["lora_lr"], 3e-4], total_steps=int(p["epochs"]) * len(tl), pct_start=0.15)
        for ep in range(int(p["epochs"])):
            net.train()
            t0 = time.time()
            tot = 0.0
            for i, b in enumerate(tl):
                if i % 20 == 0:
                    ctx.check_stop()
                x = preprocess_clips_on_gpu(b["clip"].to(device), target_hw, mean=mean, std=std, is_train=True, hflip_prob=0.5)
                yb = b["label"].to(device, torch.float32)
                yh = b["behavior_id"].to(device, torch.long)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lb, lbeh, _ = net(x)
                    loss = F.binary_cross_entropy_with_logits(lb, yb)
                    if p["aux_weight"] > 0 and (yh >= 0).any():
                        loss = loss + p["aux_weight"] * F.cross_entropy(lbeh, yh, ignore_index=-100, label_smoothing=0.05)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                tot += float(loss.item())
            log.append({"fold": fold, "epoch": ep + 1, "train_loss": tot / max(1, len(tl)), "seconds": time.time() - t0})
            ctx.save_json("train_log.json", log)
        net.eval()
        probs, embs = [], []
        with torch.no_grad():
            for i, b in enumerate(vl):
                if i % 20 == 0:
                    ctx.check_stop()
                x = preprocess_clips_on_gpu(b["clip"].to(device), target_hw, mean=mean, std=std, is_train=False)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lb, lbeh, e = net(x)
                    pr = torch.sigmoid(lb)
                    if mix_beh:
                        pr = 0.5 * pr + 0.5 * torch.softmax(lbeh, -1)[:, 4:].sum(-1)
                probs.append(pr.float().cpu().numpy())
                embs.append(e.float().cpu().numpy().astype(np.float16))
        pr = np.concatenate(probs)
        oof[pos.loc[va.clip_id].to_numpy()] = pr
        emb_rows[fold] = (va.clip_id.tolist(), np.concatenate(embs))
        state = {k: v.detach().cpu() for k, v in net.state_dict().items() if "lora" in k or "backbone" not in k}
        torch.save({"state": state, "params": p, "fold": fold}, ctx.path(f"lora_fold{fold}.pt"))
        ctx.model(f"lora_fold{fold}.pt")
        del net, opt, state
        gc.collect()
        torch.cuda.empty_cache()
    if np.isnan(oof).any():
        raise ValueError("incomplete OOF")
    ids = sum((emb_rows[f][0] for f in range(5)), [])
    np.savez_compressed(ctx.path("oof_embeddings.npz"), clip_id=np.array(ids), emb=np.concatenate([emb_rows[f][1] for f in range(5)]))
    rule = {"decode": p["decode"]}
    if p["decode"] == "window":
        rule["wthr"] = 0.5
    else:
        rule.update(agg_start=7, vthr=0.0, onset=7)
    pred = decode(w, oof, rule)
    write_oof(ctx, w, oof, pred, rule, {"epoch_selection": "final epoch (no validation selection)"})
    return {"validation": ["oof.csv", "decode.json"], "folds": 5}
