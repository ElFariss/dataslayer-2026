"""Experiment 2 (Part A): Temporal Heads on cached DINOv3 frame sequences."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.runtime_env import configure_threads

configure_threads(1)

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.exp0_benchmark_dinov3 import gather_clip_sequences, get_test_sequences
from src.folds import build_clip_windows, build_test_index, create_or_load_folds, filter_active_train_clips
from src.heads import TemporalClassifier
from src.metrics import summarize_oof_evaluation


def run_temporal_cv(
    X_tr_seq: torch.Tensor,
    X_val_seq: torch.Tensor,
    X_te_seq: torch.Tensor,
    tr_clips_all: pd.DataFrame,
    val_clips_all: pd.DataFrame,
    head_type: str,
    num_frames: int = 10,
    aux_weight: float = 0.5,
    epochs: int = 30,
    lr: float = 4e-4,
    weight_decay: float = 3e-2,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    y_val_all = val_clips_all["label"].to_numpy(dtype=np.int64)
    oof_probs = np.zeros(len(val_clips_all), dtype=np.float64)
    test_probs_folds = np.zeros((5, len(X_te_seq)), dtype=np.float64)
    device = "cuda"

    for fold in range(5):
        tr_mask = (tr_clips_all["fold"] != fold).to_numpy()
        va_mask = (val_clips_all["fold"] == fold).to_numpy()
        va_active_submask = (val_clips_all.loc[va_mask, "sec_idx"] >= 7).to_numpy()

        x_tr = X_tr_seq[tr_mask]
        x_va = X_val_seq[va_mask]
        y_tr_bin = torch.as_tensor(tr_clips_all.loc[tr_mask, "label"].to_numpy(), dtype=torch.float32, device=device)
        y_tr_beh = torch.as_tensor(tr_clips_all.loc[tr_mask, "behavior_id"].to_numpy(), dtype=torch.long, device=device)
        y_va = y_val_all[va_mask]

        mu = x_tr.mean(dim=(0, 1), keepdim=True)
        sd = x_tr.std(dim=(0, 1), keepdim=True).clamp(min=1e-5)
        x_tr_n = ((x_tr - mu) / sd).to(device)
        x_va_n = ((x_va - mu) / sd).to(device)
        x_te_n = ((X_te_seq - mu) / sd).to(device)

        model = TemporalClassifier(
            in_dim=x_tr_n.shape[-1],
            head_type=head_type,
            hidden_dim=256,
            num_frames=num_frames,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_loss = float("inf")
        best_va_probs = None
        best_te_probs = None
        n_tr = len(x_tr_n)
        bs = 128

        for ep in range(epochs):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, bs):
                idx = perm[i : i + bs]
                xb = x_tr_n[idx]
                if ep < epochs - 5:
                    xb = xb + 0.03 * torch.randn_like(xb)
                lb, l_beh = model(xb)
                loss = F.binary_cross_entropy_with_logits(lb, y_tr_bin[idx])
                if aux_weight > 0:
                    loss = loss + aux_weight * F.cross_entropy(l_beh, y_tr_beh[idx], label_smoothing=0.05)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                lb_va, lbeh_va = model(x_va_n)
                p_bin = torch.sigmoid(lb_va)
                if aux_weight > 0:
                    p_beh = torch.softmax(lbeh_va, dim=-1)[:, 4:].sum(dim=-1)
                    p_va = (0.5 * p_bin + 0.5 * p_beh).cpu().numpy()
                else:
                    p_va = p_bin.cpu().numpy()
                y_sel = y_va[va_active_submask]
                p_sel = np.clip(p_va[va_active_submask], 1e-6, 1 - 1e-6)
                val_bce = float(-np.mean(y_sel * np.log(p_sel) + (1 - y_sel) * np.log(1 - p_sel)))
                if val_bce < best_loss:
                    best_loss = val_bce
                    best_va_probs = p_va
                    lb_te, lbeh_te = model(x_te_n)
                    pt_bin = torch.sigmoid(lb_te)
                    if aux_weight > 0:
                        pt_beh = torch.softmax(lbeh_te, dim=-1)[:, 4:].sum(dim=-1)
                        best_te_probs = (0.5 * pt_bin + 0.5 * pt_beh).cpu().numpy()
                    else:
                        best_te_probs = pt_bin.cpu().numpy()

        oof_probs[va_mask] = best_va_probs
        test_probs_folds[fold] = best_te_probs

    eval_out = summarize_oof_evaluation(val_clips_all, oof_probs)
    eval_out["test_probs"] = test_probs_folds.mean(axis=0)
    return eval_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache-files",
        nargs="+",
        default=[
            "artifacts/features/vit_base_patch16_dinov3_lvd1689m__256x448__step3.pt",
            "artifacts/features/vit_large_patch16_dinov3_lvd1689m__256x448__step3.pt",
            "artifacts/features/vit_huge_plus_patch16_dinov3_lvd1689m__256x448__step3.pt",
        ],
    )
    parser.add_argument("--heads", nargs="+", default=["mean", "res_bigru", "res_attn", "attn_pool", "bigru_delta", "transformer"])
    parser.add_argument("--train-filter", default="sec6_all")
    parser.add_argument("--tag", default="exp2a_frozen_temporal")
    args = parser.parse_args()

    folds_df = create_or_load_folds()
    test_df = build_test_index()
    val_clips_all = build_clip_windows(folds_df, clip_len=30, stride=30, include_tail=False)
    tr_clips_raw = build_clip_windows(folds_df, clip_len=30, stride=15, include_tail=True)
    tr_clips_all = filter_active_train_clips(tr_clips_raw, mode=args.train_filter)

    rows = []
    best_auc = -1.0
    best_tag = None
    best_te = None

    for cf in args.cache_files:
        p = Path(cf)
        if not p.exists():
            print(f"[SKIP] Missing {p}", flush=True)
            continue
        payload = torch.load(p, map_location="cpu", weights_only=False)
        num_frames = int(payload["num_test_frames"])
        X_val_seq = gather_clip_sequences(val_clips_all, payload, num_frames=num_frames, feature_mode="cls_patch").float()
        X_tr_seq = gather_clip_sequences(tr_clips_all, payload, num_frames=num_frames, feature_mode="cls_patch").float()
        X_te_seq = get_test_sequences(payload, feature_mode="cls_patch").float()

        for head in args.heads:
            res = run_temporal_cv(
                X_tr_seq, X_val_seq, X_te_seq, tr_clips_all, val_clips_all,
                head_type=head, num_frames=num_frames, aux_weight=0.5,
            )
            ma = res["active_05"]
            mall = res["all_05"]
            mcal = res["active_cal"]
            mv = res["video_active_05"]
            rows.append({
                "backbone": f"{payload['model_name']}@{payload['hw']}",
                "head": head,
                "act_acc": round(ma["accuracy"], 4),
                "act_f1": round(ma["f1_macro"], 4),
                "act_auc": round(ma["roc_auc"], 4),
                "act_loss": round(ma["log_loss"], 4),
                "act_acc_cal": round(mcal["accuracy"], 4),
                "all_acc": round(mall["accuracy"], 4),
                "all_auc": round(mall["roc_auc"], 4),
                "vid_acc": round(mv["accuracy"], 4),
            })
            print(
                f"[EXP2A] {payload['model_name']} ({head:11s}) | "
                f"ActAcc={ma['accuracy']:.4f} ActF1={ma['f1_macro']:.4f} ActAUC={ma['roc_auc']:.4f} | "
                f"AllAcc={mall['accuracy']:.4f} | VidAcc={mv['accuracy']:.4f}",
                flush=True,
            )
            print(f"  ActBehaviors: {res['behavior_acc_active']}", flush=True)
            if ma["roc_auc"] > best_auc:
                best_auc = ma["roc_auc"]
                best_tag = f"{payload['model_name']}_{head}"
                best_te = res["test_probs"]
                res["val_df"].to_csv(f"artifacts/results/{args.tag}_best_oof.csv", index=False)
                np.save(f"artifacts/results/{args.tag}_best_test_probs.npy", best_te)

    df = pd.DataFrame(rows)
    df.to_csv(f"artifacts/results/{args.tag}.csv", index=False)
    print(f"\n=== {args.tag} Summary ===", flush=True)
    print(df.to_string(index=False), flush=True)
    if best_te is not None:
        pd.DataFrame({"id": test_df["id"], "label": (best_te >= 0.5).astype(int)}).to_csv(
            f"submissions/sub_{args.tag}.csv", index=False
        )
        print(f"Saved submissions/sub_{args.tag}.csv ({best_tag}, ActAUC={best_auc:.4f})", flush=True)


if __name__ == "__main__":
    main()
