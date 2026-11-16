"""Experiment 3: V-JEPA 2 Spatiotemporal Video Classification."""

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
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from transformers import VJEPA2ForVideoClassification

from src.dataset import IMAGENET_MEAN, IMAGENET_STD, TrainClipDataset, TestClipDataset, preprocess_clips_on_gpu
from src.folds import build_clip_windows, build_test_index, create_or_load_folds, filter_active_train_clips
from src.metrics import compute_binary_metrics, summarize_oof_evaluation


class VJEPA2DualHeadModel(nn.Module):
    """V-JEPA 2 ViT-L + SSv2 Attentive Pooler + Dual Binary/8-Behavior Heads."""

    def __init__(
        self,
        model_id: str = "facebook/vjepa2-vitl-fpc16-256-ssv2",
        mode: str = "lora",
        lora_last_k: int = 8,
        lora_r: int = 16,
        lora_alpha: int = 32,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        base = VJEPA2ForVideoClassification.from_pretrained(
            model_id,
            num_labels=2,
            ignore_mismatched_sizes=True,
            local_files_only=True,
        )
        self.vjepa2 = base.vjepa2
        self.pooler = base.pooler
        hidden_size = int(base.config.hidden_size)
        del base.classifier

        if mode == "pooler_only":
            for p in self.vjepa2.parameters():
                p.requires_grad = False
        elif mode == "lora":
            num_layers = len(self.vjepa2.encoder.layer)
            start_layer = max(0, num_layers - lora_last_k)
            target_modules = []
            for name, mod in self.vjepa2.encoder.named_modules():
                if isinstance(mod, nn.Linear) and name.startswith("layer."):
                    layer_idx = int(name.split(".")[1])
                    if layer_idx >= start_layer:
                        target_modules.append(f"encoder.{name}")
            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=target_modules,
                lora_dropout=0.1,
                bias="none",
            )
            self.vjepa2 = get_peft_model(self.vjepa2, lora_cfg)
        else:
            raise ValueError(f"Unknown V-JEPA 2 mode: {mode}")

        self.norm = nn.LayerNorm(hidden_size)
        self.head_bin = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, 1))
        self.head_beh = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, 8))

    def forward(self, pixel_values_videos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.vjepa2(pixel_values_videos=pixel_values_videos, skip_predictor=True)
        pooled = self.norm(self.pooler(out.last_hidden_state))
        return self.head_bin(pooled).squeeze(-1), self.head_beh(pooled)


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    target_hw: tuple[int, int],
    aux_weight: float,
    device: str = "cuda",
) -> np.ndarray:
    model.eval()
    probs_all = []
    for batch in loader:
        clips = batch["clip"].to(device)
        x = preprocess_clips_on_gpu(clips, target_hw, mean=IMAGENET_MEAN, std=IMAGENET_STD, is_train=False)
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
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, worker_init_fn=worker_init_fn, drop_last=False)

    model = VJEPA2DualHeadModel(
        model_id=args.model_id,
        mode=args.mode,
        lora_last_k=args.lora_last_k,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
    ).to(device)

    if fold == 0:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(
            f"[VJEPA2] {args.model_id} mode={args.mode} lora_last_k={args.lora_last_k} "
            f"| tr_clips={len(tr_clips)} va_clips={len(va_clips)} | trainable={trainable/1e6:.2f}M / {total/1e6:.2f}M",
            flush=True,
        )

    enc_params = [p for n, p in model.named_parameters() if p.requires_grad and "vjepa2" in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and "vjepa2" not in n]
    param_groups = [{"params": head_params, "lr": args.head_lr, "weight_decay": 2e-2}]
    max_lrs = [args.head_lr]
    if enc_params:
        param_groups.append({"params": enc_params, "lr": args.lora_lr, "weight_decay": 1e-2})
        max_lrs.append(args.lora_lr)

    opt = torch.optim.AdamW(param_groups)
    total_steps = args.epochs * len(tr_loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lrs, total_steps=total_steps, pct_start=0.15)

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
                clips, target_hw, mean=IMAGENET_MEAN, std=IMAGENET_STD, is_train=True, hflip_prob=args.hflip_prob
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

        va_probs = predict_loader(model, va_loader, target_hw, args.aux_weight, device)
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
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora" in k or "vjepa2" not in k}

    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    te_probs = predict_loader(model, test_loader, target_hw, args.aux_weight, device)

    del model, best_state
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    return best_va_probs, te_probs, va_clips


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="exp3_vjepa2_lora")
    parser.add_argument("--model-id", default="facebook/vjepa2-vitl-fpc16-256-ssv2")
    parser.add_argument("--mode", default="lora", choices=["pooler_only", "lora"])
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--train-stride", type=int, default=30)
    parser.add_argument("--train-filter", default="sec6_all")
    parser.add_argument("--lora-last-k", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lora-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=2e-4)
    parser.add_argument("--aux-weight", type=float, default=0.5)
    parser.add_argument("--hflip-prob", type=float, default=0.5)
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    target_hw = (256, 256)

    folds_df = create_or_load_folds()
    test_df = build_test_index()
    test_ds = TestClipDataset(test_df, num_frames=args.num_frames)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, worker_init_fn=worker_init_fn, drop_last=False)

    oof_dfs = []
    test_fold_probs = []
    for fold in args.folds:
        va_probs, te_probs, va_clips = train_one_fold(fold, folds_df, test_loader, args, target_hw)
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
