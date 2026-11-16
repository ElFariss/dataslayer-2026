"""Experiment 0: DINOv3 Backbone Benchmark & Frozen Feature Extraction."""

from __future__ import annotations

import argparse
import sys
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
from torch.utils.data import DataLoader

from src.dataset import IMAGENET_MEAN, IMAGENET_STD, PreExtractedFrameDataset, sample_frame_indices
from src.folds import build_clip_windows, build_test_index, create_or_load_folds, filter_active_train_clips
from src.metrics import summarize_oof_evaluation


def parse_hw(spec: str) -> tuple[int, int]:
    h, w = spec.lower().split("x")
    return int(h), int(w)


@torch.no_grad()
def extract_video_frame_features(
    model: nn.Module,
    frame_paths: list[str],
    target_hw: tuple[int, int],
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    batch_size: int = 128,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract float16 [CLS] and [mean_patch] features for a list of JPEG paths."""
    ds = PreExtractedFrameDataset(frame_paths)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, worker_init_fn=worker_init_fn, drop_last=False)

    mean_t = torch.tensor(mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    prefix = int(getattr(model, "num_prefix_tokens", 5))

    cls_chunks = []
    patch_chunks = []
    for step_idx, batch in enumerate(loader, start=1):
        x = batch.to(device=device, dtype=torch.float32) / 255.0
        if (x.shape[-2], x.shape[-1]) != target_hw:
            x = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False, antialias=True)
        x = (x - mean_t) / std_t
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tokens = model.forward_features(x)
            cls_tok = tokens[:, 0, :]
            patch_tok = tokens[:, prefix:, :].mean(dim=1)
        cls_chunks.append(cls_tok.cpu().to(torch.float16))
        patch_chunks.append(patch_tok.cpu().to(torch.float16))
        if step_idx % 100 == 0 or step_idx == len(loader):
            print(f"    batch {step_idx}/{len(loader)}", flush=True)

    return torch.cat(cls_chunks, dim=0), torch.cat(patch_chunks, dim=0)


def extract_and_cache_backbone(
    model_name: str,
    hw_str: str,
    folds_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sample_step: int = 3,
    num_test_frames: int = 10,
    batch_size: int = 128,
    out_dir: Path = Path("artifacts/features"),
) -> Path:
    """Extract and cache per-video and per-test-seq frame features once per backbone/resolution."""
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = model_name.replace(".", "_").replace("/", "_")
    cache_path = out_dir / f"{safe_name}__{hw_str}__step{sample_step}.pt"
    if cache_path.exists():
        print(f"[CACHE HIT] {cache_path}", flush=True)
        return cache_path

    target_hw = parse_hw(hw_str)
    device = "cuda"
    bs = min(batch_size, 96) if ("huge" in model_name or "large" in model_name) else batch_size
    print(f"[EXTRACT] Loading {model_name} (hw={target_hw}, bs={bs})...", flush=True)
    model = timm.create_model(model_name, pretrained=True, num_classes=0).to(device).eval()
    cfg = timm.data.resolve_model_data_config(model)
    mean = tuple(float(v) for v in cfg.get("mean", IMAGENET_MEAN))
    std = tuple(float(v) for v in cfg.get("std", IMAGENET_STD))

    train_paths: list[str] = []
    video_slices: dict[str, tuple[int, int, int]] = {}
    for row in folds_df.itertuples():
        fdir = Path(row.frames_dir)
        total = int(row.extracted_frames)
        indices = list(range(1, total + 1, sample_step))
        offset = len(train_paths)
        for idx in indices:
            train_paths.append(str(fdir / f"{idx:04d}.jpg"))
        video_slices[row.video_id] = (offset, len(indices), total)

    print(f"[EXTRACT] Train frames: {len(train_paths)} across {len(folds_df)} videos", flush=True)
    tr_cls, tr_patch = extract_video_frame_features(model, train_paths, target_hw, mean, std, bs, device)

    test_paths: list[str] = []
    for row in test_df.itertuples():
        files = row.frame_files
        rel_idx = sample_frame_indices(len(files), num_test_frames, jitter=False)
        for r in rel_idx:
            test_paths.append(files[int(r)])

    print(f"[EXTRACT] Test frames: {len(test_paths)} across {len(test_df)} sequences", flush=True)
    te_cls, te_patch = extract_video_frame_features(model, test_paths, target_hw, mean, std, bs, device)
    te_cls = te_cls.view(len(test_df), num_test_frames, -1)
    te_patch = te_patch.view(len(test_df), num_test_frames, -1)

    del model
    torch.cuda.empty_cache()

    payload = {
        "model_name": model_name,
        "hw": hw_str,
        "sample_step": sample_step,
        "num_test_frames": num_test_frames,
        "train_cls": tr_cls,
        "train_patch": tr_patch,
        "video_slices": video_slices,
        "test_cls": te_cls,
        "test_patch": te_patch,
        "test_ids": list(test_df["id"]),
    }
    torch.save(payload, cache_path)
    print(f"[SAVED] {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return cache_path


def gather_clip_sequences(
    clips_df: pd.DataFrame,
    payload: dict,
    num_frames: int = 10,
    feature_mode: str = "cls_patch",
) -> torch.Tensor:
    """Slice (N_clips, num_frames, D) tensor from cached video-level frame features."""
    step = int(payload["sample_step"])
    tr_cls = payload["train_cls"]
    tr_patch = payload["train_patch"]
    slices = payload["video_slices"]

    seqs = []
    for row in clips_df.itertuples():
        offset, count, _ = slices[row.video_id]
        raw_frames = np.linspace(int(row.start_frame), int(row.end_frame), num_frames)
        sampled_pos = np.clip(np.round((raw_frames - 1) / step).astype(np.int64), 0, count - 1)
        idx = torch.as_tensor(offset + sampled_pos, dtype=torch.long)
        if feature_mode == "cls":
            feat = tr_cls[idx]
        elif feature_mode == "patch":
            feat = tr_patch[idx]
        else:
            feat = torch.cat([tr_cls[idx], tr_patch[idx]], dim=-1)
        seqs.append(feat)
    return torch.stack(seqs, dim=0)


def get_test_sequences(payload: dict, feature_mode: str = "cls_patch") -> torch.Tensor:
    if feature_mode == "cls":
        return payload["test_cls"]
    if feature_mode == "patch":
        return payload["test_patch"]
    return torch.cat([payload["test_cls"], payload["test_patch"]], dim=-1)


def train_linear_baseline_cv(
    payload: dict,
    folds_df: pd.DataFrame,
    feature_mode: str = "cls_patch",
    train_filter: str = "active_cheat",
    aux_weight: float = 0.5,
    epochs: int = 35,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
) -> dict:
    """Train 5-fold mean-pooled linear baseline on frozen features and evaluate OOF."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    val_clips_all = build_clip_windows(folds_df, clip_len=30, stride=30, include_tail=False)
    tr_clips_raw = build_clip_windows(folds_df, clip_len=30, stride=15, include_tail=True)
    tr_clips_all = filter_active_train_clips(tr_clips_raw, mode=train_filter)

    num_frames = int(payload["num_test_frames"])
    X_val_pool = gather_clip_sequences(val_clips_all, payload, num_frames=num_frames, feature_mode=feature_mode).float().mean(dim=1)
    X_tr_pool = gather_clip_sequences(tr_clips_all, payload, num_frames=num_frames, feature_mode=feature_mode).float().mean(dim=1)
    X_te_pool = get_test_sequences(payload, feature_mode=feature_mode).float().mean(dim=1)

    y_val_all = val_clips_all["label"].to_numpy(dtype=np.int64)
    oof_probs = np.zeros(len(val_clips_all), dtype=np.float64)
    test_probs_folds = np.zeros((5, len(X_te_pool)), dtype=np.float64)
    device = "cuda"

    for fold in range(5):
        tr_mask = (tr_clips_all["fold"] != fold).to_numpy()
        va_mask = (val_clips_all["fold"] == fold).to_numpy()
        va_active_submask = (val_clips_all.loc[va_mask, "sec_idx"] >= 7).to_numpy()

        x_tr = X_tr_pool[tr_mask]
        y_tr_bin = torch.as_tensor(tr_clips_all.loc[tr_mask, "label"].to_numpy(), dtype=torch.float32)
        y_tr_beh = torch.as_tensor(tr_clips_all.loc[tr_mask, "behavior_id"].to_numpy(), dtype=torch.long)
        x_va = X_val_pool[va_mask]
        y_va = y_val_all[va_mask]

        mu = x_tr.mean(dim=0, keepdim=True)
        sd = x_tr.std(dim=0, keepdim=True).clamp(min=1e-5)
        x_tr_n = ((x_tr - mu) / sd).to(device)
        x_va_n = ((x_va - mu) / sd).to(device)
        x_te_n = ((X_te_pool - mu) / sd).to(device)

        in_dim = x_tr_n.shape[1]
        head_bin = nn.Sequential(nn.Dropout(0.35), nn.Linear(in_dim, 1)).to(device)
        head_beh = nn.Sequential(nn.Dropout(0.35), nn.Linear(in_dim, 8)).to(device)
        opt = torch.optim.AdamW(list(head_bin.parameters()) + list(head_beh.parameters()), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        y_tr_bin_d = y_tr_bin.to(device)
        y_tr_beh_d = y_tr_beh.to(device)

        best_loss = float("inf")
        best_va_probs = None
        best_te_probs = None

        n_tr = len(x_tr_n)
        bs = 256
        for ep in range(epochs):
            head_bin.train()
            head_beh.train()
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, bs):
                idx = perm[i : i + bs]
                xb = x_tr_n[idx]
                lb = head_bin(xb).squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(lb, y_tr_bin_d[idx])
                if aux_weight > 0:
                    loss = loss + aux_weight * F.cross_entropy(head_beh(xb), y_tr_beh_d[idx], label_smoothing=0.05)
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()

            head_bin.eval()
            head_beh.eval()
            with torch.no_grad():
                p_va_bin = torch.sigmoid(head_bin(x_va_n).squeeze(-1))
                if aux_weight > 0:
                    p_va_beh = torch.softmax(head_beh(x_va_n), dim=-1)[:, 4:].sum(dim=-1)
                    p_va = (0.5 * p_va_bin + 0.5 * p_va_beh).cpu().numpy()
                else:
                    p_va = p_va_bin.cpu().numpy()
                # Early stopping on active validation slice (sec >= 7)
                y_sel = y_va[va_active_submask]
                p_sel = np.clip(p_va[va_active_submask], 1e-6, 1 - 1e-6)
                val_bce = float(-np.mean(y_sel * np.log(p_sel) + (1 - y_sel) * np.log(1 - p_sel)))
                if val_bce < best_loss:
                    best_loss = val_bce
                    best_va_probs = p_va
                    p_te_bin = torch.sigmoid(head_bin(x_te_n).squeeze(-1))
                    if aux_weight > 0:
                        p_te_beh = torch.softmax(head_beh(x_te_n), dim=-1)[:, 4:].sum(dim=-1)
                        best_te_probs = (0.5 * p_te_bin + 0.5 * p_te_beh).cpu().numpy()
                    else:
                        best_te_probs = p_te_bin.cpu().numpy()

        oof_probs[va_mask] = best_va_probs
        test_probs_folds[fold] = best_te_probs

    eval_out = summarize_oof_evaluation(val_clips_all, oof_probs)
    eval_out["test_probs"] = test_probs_folds.mean(axis=0)
    return eval_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "vit_small_patch16_dinov3.lvd1689m@256x448",
            "vit_base_patch16_dinov3.lvd1689m@224x224",
            "vit_base_patch16_dinov3.lvd1689m@256x448",
            "vit_large_patch16_dinov3.lvd1689m@256x448",
            "vit_huge_plus_patch16_dinov3.lvd1689m@256x448",
        ],
    )
    parser.add_argument("--batch-size", type=int, default=160)
    args = parser.parse_args()

    folds_df = create_or_load_folds()
    test_df = build_test_index()
    print(f"Folds ready: {len(folds_df)} videos / {folds_df['subject'].nunique()} subjects; Test: {len(test_df)} seqs", flush=True)

    results_summary = []
    Path("artifacts/results").mkdir(parents=True, exist_ok=True)
    Path("submissions").mkdir(parents=True, exist_ok=True)

    best_auc = -1.0
    best_spec = None
    best_test_probs = None

    for spec in args.models:
        model_name, hw_str = spec.split("@")
        try:
            cache_path = extract_and_cache_backbone(
                model_name=model_name,
                hw_str=hw_str,
                folds_df=folds_df,
                test_df=test_df,
                sample_step=3,
                num_test_frames=10,
                batch_size=args.batch_size,
            )
            payload = torch.load(cache_path, map_location="cpu", weights_only=False)
            # Benchmark train_filter ("all" vs "active_cheat") and feature_mode ("cls" vs "cls_patch")
            configs = [
                ("cls", "all", 0.0),
                ("cls_patch", "all", 0.5),
                ("cls_patch", "active_cheat", 0.5),
                ("cls_patch", "sec6_all", 0.5),
            ]
            for feat_mode, tr_filter, aux_w in configs:
                res = train_linear_baseline_cv(
                    payload, folds_df, feature_mode=feat_mode, train_filter=tr_filter, aux_weight=aux_w
                )
                ma = res["active_05"]
                mall = res["all_05"]
                mcal = res["active_cal"]
                mv = res["video_active_05"]
                row = {
                    "spec": spec,
                    "feat": feat_mode,
                    "filter": tr_filter,
                    "aux": aux_w,
                    "act_acc": round(ma["accuracy"], 4),
                    "act_f1": round(ma["f1_macro"], 4),
                    "act_auc": round(ma["roc_auc"], 4),
                    "act_loss": round(ma["log_loss"], 4),
                    "act_acc_cal": round(mcal["accuracy"], 4),
                    "all_acc": round(mall["accuracy"], 4),
                    "all_auc": round(mall["roc_auc"], 4),
                    "vid_acc": round(mv["accuracy"], 4),
                    "vid_auc": round(mv["roc_auc"], 4),
                }
                results_summary.append(row)
                print(
                    f"[EXP0] {spec:46s} {feat_mode:9s} {tr_filter:12s} | "
                    f"ActAcc={ma['accuracy']:.4f} ActF1={ma['f1_macro']:.4f} ActAUC={ma['roc_auc']:.4f} | "
                    f"AllAcc={mall['accuracy']:.4f} AllAUC={mall['roc_auc']:.4f} | VidAcc={mv['accuracy']:.4f}",
                    flush=True,
                )
                if tr_filter == "active_cheat":
                    print(f"  ActBehaviors: {res['behavior_acc_active']} | Ang={res['angle_acc_active']}", flush=True)
                if ma["roc_auc"] > best_auc:
                    best_auc = ma["roc_auc"]
                    best_spec = f"{spec}__{feat_mode}__{tr_filter}"
                    best_test_probs = res["test_probs"]
                    res["val_df"].to_csv("artifacts/results/exp0_best_oof.csv", index=False)
                    np.save("artifacts/results/exp0_best_test_probs.npy", best_test_probs)
        except Exception as exc:
            print(f"[ERROR] {spec}: {type(exc).__name__}: {exc}", flush=True)

    summary_df = pd.DataFrame(results_summary)
    summary_df.to_csv("artifacts/results/exp0_dinov3_benchmark.csv", index=False)
    print("\n=== Experiment 0 Summary ===", flush=True)
    print(summary_df.to_string(index=False), flush=True)

    if best_test_probs is not None:
        sub = pd.DataFrame({"id": test_df["id"], "label": (best_test_probs >= 0.5).astype(int)})
        sub.to_csv("submissions/sub_exp0_dinov3_baseline.csv", index=False)
        print(f"\nSaved best Exp0 baseline ({best_spec}, ActAUC={best_auc:.4f}) -> submissions/sub_exp0_dinov3_baseline.csv", flush=True)
        print("Test pred counts:", sub["label"].value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    main()
