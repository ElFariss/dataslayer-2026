"""Experiment 1 & 2B: End-to-End DINOv3 LoRA Fine-Tuning (with MeanPool or Temporal Head)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.runtime_env import configure_threads, worker_init_fn

configure_threads(1)

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader

from src.dataset import IMAGENET_MEAN, IMAGENET_STD, TrainClipDataset, TestClipDataset, preprocess_clips_on_gpu
from src.folds import build_clip_windows, build_test_index, create_or_load_folds, filter_active_train_clips
from src.heads import TemporalClassifier
from src.metrics import compute_binary_metrics, summarize_oof_evaluation


class DINOv3ClipModel(nn.Module):
    """DINOv3 (with LoRA on last K blocks) + Shared Temporal/Pooling Head."""

    def __init__(
        self,
        model_name: str,
        lora_last_k: int = 8,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.1,
        head_type: str = "mean",
        num_frames: int = 8,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
        num_blocks = len(backbone.blocks)
        self.prefix_tokens = int(getattr(backbone, "num_prefix_tokens", 5))
        embed_dim = backbone.num_features

        start_blk = max(0, num_blocks - lora_last_k)
        target_modules = [
            f"blocks.{i}.{sub}"
            for i in range(start_blk, num_blocks)
            for sub in ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")
        ]
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            lora_dropout=lora_dropout,
            bias="none",
        )
        self.backbone = get_peft_model(backbone, lora_cfg)
        self.head = TemporalClassifier(
            in_dim=embed_dim * 2,
            head_type=head_type,
            hidden_dim=256,
            num_frames=num_frames,
            dropout=dropout,
        )

    def forward(self, x_clips: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, c, h, w = x_clips.shape
        tokens = self.backbone.forward_features(x_clips.view(b * t, c, h, w))
        cls_tok = tokens[:, 0, :]
        patch_tok = tokens[:, self.prefix_tokens :, :].mean(dim=1)
        seq = torch.cat([cls_tok, patch_tok], dim=-1).view(b, t, -1)
        return self.head(seq)


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    target_hw: tuple[int, int],
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    aux_weight: float,
    device: str = "cuda",
) -> np.ndarray:
    model.eval()
    probs_all = []
    for batch in loader:
        clips = batch["clip"].to(device)
        x = preprocess_clips_on_gpu(clips, target_hw, mean=mean, std=std, is_train=False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lb, lbeh = model(x)
            p_bin = torch.sigmoid(lb)
            if aux_weight > 0:
                p_beh = torch.softmax(lbeh, dim=-1)[:, 4:].sum(dim=-1)
                p = 0.5 * p_bin + 0.5 * p_beh
            else:
                p = p_bin
        probs_all.append(p.float().cpu().numpy())
    return np.concatenate(probs_all, axis=0)


def train_one_fold(
    fold: int,
    folds_df: pd.DataFrame,
    test_loader: DataLoader,
    args: argparse.Namespace,
    target_hw: tuple[int, int],
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    device = "cuda"
    tr_videos = folds_df[folds_df["fold"] != fold]
    va_videos = folds_df[folds_df["fold"] == fold]

    tr_clips_raw = build_clip_windows(tr_videos, clip_len=30, stride=args.train_stride, include_tail=True)
    tr_clips = filter_active_train_clips(tr_clips_raw, mode=args.train_filter)
    va_clips = build_clip_windows(va_videos, clip_len=30, stride=30, include_tail=False)

    tr_ds = TrainClipDataset(
        tr_clips,
        num_frames=args.num_frames,
        clip_len=30,
        is_train=True,
        random_window_jitter=8,
        seed=args.seed + fold * 100,
    )
    va_ds = TrainClipDataset(va_clips, num_frames=args.num_frames, clip_len=30, is_train=False)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, worker_init_fn=worker_init_fn, drop_last=False)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=2, worker_init_fn=worker_init_fn, drop_last=False)

    model = DINOv3ClipModel(
        model_name=args.model_name,
        lora_last_k=args.lora_last_k,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.1,
        head_type=args.head_type,
        num_frames=args.num_frames,
    ).to(device)

    if fold == 0:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(
            f"[MODEL] {args.model_name} | lora_last_k={args.lora_last_k} head={args.head_type} filter={args.train_filter} "
            f"| tr_clips={len(tr_clips)} va_clips={len(va_clips)} | trainable={trainable/1e6:.2f}M / {total/1e6:.2f}M",
            flush=True,
        )

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone" in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone" not in n]
    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lora_lr, "weight_decay": 1e-2},
            {"params": head_params, "lr": args.head_lr, "weight_decay": 2e-2},
        ]
    )
    total_steps = args.epochs * len(tr_loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=[args.lora_lr, args.head_lr],
        total_steps=total_steps,
        pct_start=0.15,
    )

    y_va = va_clips["label"].to_numpy(dtype=np.int64)
    va_act_mask = (va_clips["sec_idx"] >= 7).to_numpy()
    best_loss = float("inf")
    best_va_probs = None
    best_state = None

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss_sum = 0.0
        n_batches = 0
        for batch in tr_loader:
            clips = batch["clip"].to(device)
            y_bin = batch["label"].to(device=device, dtype=torch.float32)
            y_beh = batch["behavior_id"].to(device=device, dtype=torch.long)

            x = preprocess_clips_on_gpu(
                clips, target_hw, mean=mean, std=std, is_train=True, hflip_prob=args.hflip_prob
            )
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lb, lbeh = model(x)
                loss = F.binary_cross_entropy_with_logits(lb, y_bin)
                if args.aux_weight > 0:
                    loss = loss + args.aux_weight * F.cross_entropy(lbeh, y_beh, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_loss_sum += float(loss.item())
            n_batches += 1

        va_probs = predict_loader(model, va_loader, target_hw, mean, std, args.aux_weight, device)
        m_act = compute_binary_metrics(y_va[va_act_mask], va_probs[va_act_mask], threshold=0.5)
        m_all = compute_binary_metrics(y_va, va_probs, threshold=0.5)
        dt = time.time() - t0
        print(
            f"  [Fold {fold} Ep {ep}/{args.epochs}] tr_loss={tr_loss_sum/max(1,n_batches):.4f} "
            f"| ActLoss={m_act['log_loss']:.4f} ActAcc={m_act['accuracy']:.4f} ActAUC={m_act['roc_auc']:.4f} "
            f"| AllAUC={m_all['roc_auc']:.4f} ({dt:.1f}s)",
            flush=True,
        )
        if m_act["log_loss"] < best_loss:
            best_loss = m_act["log_loss"]
            best_va_probs = va_probs
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora" in k or "backbone" not in k}

    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    te_probs = predict_loader(model, test_loader, target_hw, mean, std, args.aux_weight, device)

    del model, best_state
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    return best_va_probs, te_probs, va_clips


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="exp1_dinov3_lora")
    parser.add_argument("--model-name", default="vit_large_patch16_dinov3.lvd1689m")
    parser.add_argument("--hw", default="256x448")
    parser.add_argument("--num-frames", type=int, default=8)
    parser.add_argument("--train-stride", type=int, default=30)
    parser.add_argument("--train-filter", default="sec6_all")
    parser.add_argument("--lora-last-k", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--head-type", default="mean", choices=["mean", "attn_pool", "bigru_delta", "transformer", "res_bigru", "res_attn"])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lora-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--aux-weight", type=float, default=0.5)
    parser.add_argument("--hflip-prob", type=float, default=0.5)
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    h, w = args.hw.lower().split("x")
    target_hw = (int(h), int(w))

    folds_df = create_or_load_folds()
    test_df = build_test_index()
    test_ds = TestClipDataset(test_df, num_frames=args.num_frames)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=2, worker_init_fn=worker_init_fn, drop_last=False)

    tmp_m = timm.create_model(args.model_name, pretrained=False, num_classes=0)
    cfg = timm.data.resolve_model_data_config(tmp_m)
    mean = tuple(float(v) for v in cfg.get("mean", IMAGENET_MEAN))
    std = tuple(float(v) for v in cfg.get("std", IMAGENET_STD))
    del tmp_m

    oof_dfs = []
    test_fold_probs = []
    for fold in args.folds:
        va_probs, te_probs, va_clips = train_one_fold(fold, folds_df, test_loader, args, target_hw, mean, std)
        va_clips = va_clips.copy()
        va_clips["prob"] = va_probs
        oof_dfs.append(va_clips)
        test_fold_probs.append(te_probs)

    oof_df = pd.concat(oof_dfs, ignore_index=True)
    eval_out = summarize_oof_evaluation(oof_df, oof_df["prob"].to_numpy())
    ma = eval_out["active_05"]
    mcal = eval_out["active_cal"]
    mall = eval_out["all_05"]
    mv = eval_out["video_active_05"]

    print(
        f"\n=== [{args.tag}] OOF Summary (folds={args.folds}) ===\n"
        f"  Active@0.5: Acc={ma['accuracy']:.4f} F1={ma['f1_macro']:.4f} AUC={ma['roc_auc']:.4f} Loss={ma['log_loss']:.4f}\n"
        f"  Active@cal({mcal['threshold']:.3f}): Acc={mcal['accuracy']:.4f} F1={mcal['f1_macro']:.4f}\n"
        f"  All@0.5:    Acc={mall['accuracy']:.4f} AUC={mall['roc_auc']:.4f} | Video@0.5: Acc={mv['accuracy']:.4f} AUC={mv['roc_auc']:.4f}\n"
        f"  Behaviors:  {eval_out['behavior_acc_active']} | Ang={eval_out['angle_acc_active']}",
        flush=True,
    )

    Path("artifacts/results").mkdir(parents=True, exist_ok=True)
    Path("submissions").mkdir(parents=True, exist_ok=True)
    eval_out["val_df"].to_csv(f"artifacts/results/{args.tag}_oof.csv", index=False)
    te_mean = np.mean(test_fold_probs, axis=0)
    np.save(f"artifacts/results/{args.tag}_test_probs.npy", te_mean)
    if len(args.folds) == 5:
        sub = pd.DataFrame({"id": test_df["id"], "label": (te_mean >= 0.5).astype(int)})
        sub.to_csv(f"submissions/sub_{args.tag}.csv", index=False)
        print(f"Saved submissions/sub_{args.tag}.csv | Test counts={sub['label'].value_counts().to_dict()}", flush=True)


if __name__ == "__main__":
    main()
