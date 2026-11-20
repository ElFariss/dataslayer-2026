"""Domain-adapted V-JEPA 2 ViT-g LoRA using native cached VJEPA2Predictor + all-second target_h2.

Compliant 5-fold subject CV (artifacts/folds.csv):
  - Single-window inference only (skip_predictor=True, zero cross-window or test-set leakage).
  - Trains on ALL seconds (sec 0..17) with binary target_h2 + 9-class active behavior (beh9).
  - Native pixel-space JEPA domain adaptation on training folds via cached VJEPA2Predictor
    (spatiotemporal future + block masking against frozen no-adapter V-JEPA2 target latents).
  - Phase-safe sliding-window jitter (never crosses the sec=7 boundary).
  - Optional fold-strict inner-CV cross-second teacher logit distillation.
"""
from __future__ import annotations

import argparse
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
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from torchvision.io import ImageReadMode, read_image  # noqa: E402
from transformers import VJEPA2ForVideoClassification  # noqa: E402
from transformers.models.vjepa2 import modeling_vjepa2 as mv  # noqa: E402

from src.dataset import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    TestClipDataset,
    preprocess_clips_on_gpu,
    sample_frame_indices,
)
from src.folds import build_clip_windows, build_test_index  # noqa: E402

P = Path(__file__).resolve().parent.parent
MODEL = "facebook/vjepa2-vitg-fpc64-384-ssv2"


def _pos_ids(self, x, masks=None):  # rectangular-grid RoPE positions (encoder + predictor)
    gh, gw = getattr(self, "gh", self.grid_size), getattr(self, "gw", self.grid_size)
    ids = (
        torch.arange(x.size(1), device=x.device)
        if masks is None
        else masks.unsqueeze(1).repeat(1, self.num_attention_heads, 1)
    )
    tpf = gh * gw
    f = ids // tpf
    r = ids - f * tpf
    h = r // gw
    return f, h, r - h * gw


mv.VJEPA2RopeAttention.get_position_ids = _pos_ids


def macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    y, p = np.asarray(y, dtype=np.int64), np.asarray(p, dtype=np.int64)
    out = []
    for c in (0, 1):
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        out.append(0.0 if tp == 0 else 2.0 * tp / (2 * tp + fp + fn))
    return float(0.5 * (out[0] + out[1]))


def nested_cv_f1(y: np.ndarray, p: np.ndarray, folds: np.ndarray) -> tuple[float, list[float]]:
    pred = np.zeros(len(y), dtype=np.int64)
    thrs = []
    for f in sorted(np.unique(folds)):
        tr, va = folds != f, folds == f
        ts = np.linspace(0.05, 0.95, 91)
        bt = float(ts[int(np.argmax([macro_f1(y[tr], (p[tr] >= t).astype(int)) for t in ts]))])
        thrs.append(bt)
        pred[va] = (p[va] >= bt).astype(int)
    return macro_f1(y, pred), thrs


class PhaseSafeTrainClipDataset(Dataset):
    """Loads 1s clips with phase-safe jitter that never crosses sec=7."""

    def __init__(self, df: pd.DataFrame, num_frames: int = 16, clip_len: int = 30,
                 is_train: bool = True, jitter: int = 12, seed: int = 42):
        self.df = df.reset_index(drop=True)
        self.num_frames = int(num_frames)
        self.clip_len = int(clip_len)
        self.is_train = bool(is_train)
        self.jitter = int(jitter)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        frames_dir = Path(row["frames_dir"])
        total = int(row["total_frames"])
        start = int(row["start_frame"])
        sec_idx = int(row["sec_idx"])
        label = int(row["label"])
        beh = int(row["behavior_id"])

        rng = (
            np.random.default_rng(self.seed + idx * 1009 + int(torch.randint(0, 100000, (1,)).item()))
            if self.is_train
            else None
        )
        if self.is_train and self.jitter > 0:
            max_start = max(1, total - self.clip_len + 1)
            if label == 1 and sec_idx < 7:
                lo_s, hi_s = 1, max(1, min(max_start, 7 * 30 - self.clip_len))
            elif label == 1 and sec_idx >= 7:
                lo_s, hi_s = min(max_start, 7 * 30 + 1), max_start
            else:
                lo_s, hi_s = 1, max_start
            shift = int(rng.integers(-self.jitter, self.jitter + 1))
            start = max(lo_s, min(hi_s, start + shift))

        rel = sample_frame_indices(self.clip_len, self.num_frames, jitter=self.is_train, rng=rng)
        imgs = [read_image(str(frames_dir / f"{min(total, start + int(r)):04d}.jpg"), mode=ImageReadMode.RGB) for r in rel]
        y_h2 = 1 if (label == 1 and sec_idx >= 7) else 0
        y_beh9 = beh if label == 0 else (beh if sec_idx >= 7 else 8)
        return {
            "clip": torch.stack(imgs, dim=0),
            "y_h2": y_h2,
            "y_beh9": y_beh9,
            "clip_id": row["clip_id"],
        }


def sample_jepa_masks(bsz: int, nt: int, gh: int, gw: int, step: int, rng: np.random.Generator, dev: str
                      ) -> tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic-length (B, N_ctx) & (B, N_tgt) index masks for VJEPA2Predictor."""
    tpf = gh * gw
    n_tok = nt * tpf
    all_idx = np.arange(n_tok, dtype=np.int64)
    if step % 2 == 0:
        # Mode A: temporal future prediction (first nt//2 tubelets -> last nt - nt//2 tubelets)
        mid = nt // 2
        ctx = np.arange(0, mid * tpf, dtype=np.int64)
        tgt = np.arange(mid * tpf, n_tok, dtype=np.int64)
        ctx_m = np.broadcast_to(ctx[None, :], (bsz, len(ctx))).copy()
        tgt_m = np.broadcast_to(tgt[None, :], (bsz, len(tgt))).copy()
    else:
        # Mode B: spatial block across later tubelets (t >= 1)
        bh = max(2, int(round(0.65 * gh)))
        bw = max(2, int(round(0.65 * gw)))
        t0 = 1 if nt > 2 else 0
        ctx_list, tgt_list = [], []
        for _ in range(bsz):
            h0 = int(rng.integers(0, gh - bh + 1))
            w0 = int(rng.integers(0, gw - bw + 1))
            mask_bool = np.zeros((nt, gh, gw), dtype=bool)
            mask_bool[t0:, h0:h0 + bh, w0:w0 + bw] = True
            flat = mask_bool.reshape(-1)
            tgt_list.append(all_idx[flat])
            ctx_list.append(all_idx[~flat])
        ctx_m = np.stack(ctx_list, axis=0)
        tgt_m = np.stack(tgt_list, axis=0)
    return torch.from_numpy(ctx_m).to(dev), torch.from_numpy(tgt_m).to(dev)


class JepaDomainLoRANet(nn.Module):
    def __init__(self, k: int, hw: tuple[int, int], grad_ckpt: bool = True):
        super().__init__()
        base = VJEPA2ForVideoClassification.from_pretrained(
            MODEL, torch_dtype=torch.float32, device_map="cuda",
            local_files_only=True, attn_implementation="sdpa",
        )
        self.enc, self.pooler = base.vjepa2, base.pooler
        d = int(base.config.hidden_size)
        del base.classifier
        for m in self.enc.modules():
            if isinstance(m, mv.VJEPA2RopeAttention):
                m.gh, m.gw = hw[0] // 16, hw[1] // 16
        for q in self.enc.parameters():
            q.requires_grad = False

        nl = len(self.enc.encoder.layer)
        tm = [
            f"encoder.layer.{i}.{s}"
            for i in range(nl - k, nl)
            for s in ("attention.query", "attention.key", "attention.value", "attention.proj", "mlp.fc1", "mlp.fc2")
        ]
        self.enc = get_peft_model(
            self.enc,
            LoraConfig(r=16, lora_alpha=32, target_modules=tm, lora_dropout=0.1, bias="none"),
        )
        if grad_ckpt:
            self.enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.enc.enable_input_require_grads()

        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(0.35)
        self.head_bin = nn.Linear(d, 1)
        self.head_beh9 = nn.Linear(d, 9)

    def forward(self, x: torch.Tensor, ctx_mask: torch.Tensor | None = None,
                tgt_mask: torch.Tensor | None = None, skip_predictor: bool = True):
        if skip_predictor:
            out = self.enc(pixel_values_videos=x, skip_predictor=True)
            pred = None
        else:
            out = self.enc(
                pixel_values_videos=x,
                context_mask=[ctx_mask],
                target_mask=[tgt_mask],
                skip_predictor=False,
            )
            pred = out.predictor_output.last_hidden_state
        z = self.drop(self.norm(self.pooler(out.last_hidden_state)))
        return self.head_bin(z).squeeze(-1), self.head_beh9(z), pred


def predict(net: JepaDomainLoRANet, loader: DataLoader, hw: tuple[int, int], key: str
            ) -> tuple[np.ndarray, np.ndarray, list[str]]:
    net.eval()
    out_c, out_b, ids = [], [], []
    with torch.no_grad():
        for b in loader:
            x = preprocess_clips_on_gpu(b["clip"].cuda(), hw, mean=IMAGENET_MEAN, std=IMAGENET_STD, is_train=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                zb, z9, _ = net(x, skip_predictor=True)
                pb = torch.sigmoid(zb.float())
                p9 = torch.softmax(z9.float(), dim=-1)[:, 4:8].sum(dim=-1)
                pc = 0.5 * pb + 0.5 * p9
            out_c.append(pc.cpu().numpy())
            out_b.append(pb.cpu().numpy())
            ids += list(b[key])
    return np.concatenate(out_c), np.concatenate(out_b), ids


def verify_compliance(net: JepaDomainLoRANet, te_df: pd.DataFrame, frames: int, hw: tuple[int, int]) -> float:
    net.eval()
    sub_df = te_df.iloc[:16].reset_index(drop=True)
    ds = TestClipDataset(sub_df, num_frames=frames)
    clips = torch.stack([ds[i]["clip"] for i in range(len(ds))], dim=0).cuda()
    x_batch = preprocess_clips_on_gpu(clips, hw, mean=IMAGENET_MEAN, std=IMAGENET_STD, is_train=False)
    with torch.no_grad():
        zb_b, z9_b, _ = net(x_batch, skip_predictor=True)
        pc_b = (0.5 * torch.sigmoid(zb_b) + 0.5 * torch.softmax(z9_b, dim=-1)[:, 4:8].sum(-1)).cpu().numpy()
        pc_s = []
        for i in range(len(ds)):
            zb_1, z9_1, _ = net(x_batch[i:i + 1], skip_predictor=True)
            pc_1 = 0.5 * torch.sigmoid(zb_1) + 0.5 * torch.softmax(z9_1, dim=-1)[:, 4:8].sum(-1)
            pc_s.append(float(pc_1.item()))
    diff = float(np.max(np.abs(pc_b - np.asarray(pc_s))))
    assert diff < 1e-4, f"Compliance check FAILED (fp32): max_abs_diff={diff:.6e}"
    return diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--data-root", default="/tmp/ds4-faris/kagglehub/competitions/data-slayer-4")
    ap.add_argument("--teacher-dir", default="/tmp/ds4-faris/compliant_runs")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--hw", type=int, nargs=2, default=[256, 448])
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lora-lr", type=float, default=6e-5)
    ap.add_argument("--head-lr", type=float, default=3e-4)
    ap.add_argument("--jepa-w", type=float, default=0.35)
    ap.add_argument("--distill", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--verify-compliance", action="store_true")
    a = ap.parse_args()

    hw = tuple(a.hw)
    gh, gw = hw[0] // 16, hw[1] // 16
    nt = a.frames // 2
    out = P / "vjepa_runs" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    w = pd.read_csv(P / "campaign_data/windows.csv")
    folds_df = pd.read_csv(P / "artifacts/folds.csv")
    folds_df["frames_dir"] = [str(P / d) for d in folds_df.frames_dir]
    te = build_test_index(Path(a.data_root))
    if a.smoke:
        te = te.iloc[:16].reset_index(drop=True)
        a.folds = [0]
        a.epochs = 1
    te_dl = DataLoader(TestClipDataset(te, num_frames=a.frames), batch_size=max(1, a.bs), num_workers=4, worker_init_fn=worker_init_fn)

    oof_c = pd.Series(np.nan, index=w.clip_id)
    oof_b = pd.Series(np.nan, index=w.clip_id)
    te_c_list, te_b_list, log = [], [], []
    t_start = time.time()

    for f in a.folds:
        ckpt_npz = out / f"fold{f}.npz"
        if ckpt_npz.exists() and not a.smoke:
            z = np.load(ckpt_npz)
            oof_c.loc[z["va_ids"]] = z["va_prob"]
            oof_b.loc[z["va_ids"]] = z["va_prob_bin"]
            te_c_list.append(z["te_prob"])
            te_b_list.append(z["te_prob_bin"])
            print(f"[{a.tag}] fold {f} resumed from cache", flush=True)
            continue

        tr = build_clip_windows(folds_df[folds_df.fold != f], clip_len=30, stride=30, include_tail=False)
        va = build_clip_windows(folds_df[folds_df.fold == f], clip_len=30, stride=30, include_tail=False)
        if a.smoke:
            tr = tr.sample(n=16, random_state=a.seed).reset_index(drop=True)
            va = va.iloc[:16].reset_index(drop=True)

        # Optional fold-strict inner-OOF teacher soft logits (aligned by clip_id)
        teacher_map = None
        if a.distill > 0:
            t_matches = sorted(Path(a.teacher_dir).glob(f"_teacher_cache_*_f{f}.npz"), key=lambda p: p.stat().st_mtime)
            if t_matches:
                zt = np.load(t_matches[-1])["z_teacher"]
                if len(zt) == len(w):
                    teacher_map = dict(zip(w.clip_id.astype(str), zt.astype(np.float32)))
                    print(f"[{a.tag}] f={f} loaded fold-strict teacher cache {t_matches[-1].name}", flush=True)

        tl = DataLoader(
            PhaseSafeTrainClipDataset(tr, num_frames=a.frames, is_train=True, jitter=12, seed=a.seed + 100 * f),
            batch_size=a.bs, shuffle=True, num_workers=4, worker_init_fn=worker_init_fn, drop_last=True,
        )
        vl = DataLoader(
            PhaseSafeTrainClipDataset(va, num_frames=a.frames, is_train=False, jitter=0),
            batch_size=max(1, a.bs), shuffle=False, num_workers=4, worker_init_fn=worker_init_fn,
        )

        net = JepaDomainLoRANet(a.k, hw, grad_ckpt=not a.no_grad_ckpt).cuda()
        lp = [q for n, q in net.named_parameters() if q.requires_grad and n.startswith(("enc.", "pooler."))]
        hp = [q for n, q in net.named_parameters() if q.requires_grad and not n.startswith(("enc.", "pooler."))]
        if f == a.folds[0]:
            print(
                f"[{a.tag}] trainable lora+pooler={sum(q.numel() for q in lp)/1e6:.2f}M "
                f"heads={sum(q.numel() for q in hp)/1e6:.2f}M tr={len(tr)} va={len(va)} hw={hw}",
                flush=True,
            )

        opt = torch.optim.AdamW([
            {"params": lp, "lr": a.lora_lr, "weight_decay": 2e-2},
            {"params": hp, "lr": a.head_lr, "weight_decay": 3e-2},
        ])
        updates_per_ep = max(1, (len(tl) + a.grad_accum - 1) // a.grad_accum)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=[a.lora_lr, a.head_lr],
            total_steps=max(1, a.epochs * updates_per_ep), pct_start=0.15,
        )
        rng = np.random.default_rng(a.seed + 777 * f)

        for ep in range(a.epochs):
            net.train()
            t0, tot = time.time(), 0.0
            opt.zero_grad(set_to_none=True)
            for i, b in enumerate(tl):
                x = preprocess_clips_on_gpu(b["clip"].cuda(), hw, mean=IMAGENET_MEAN, std=IMAGENET_STD, is_train=True, hflip_prob=0.5)
                yh2 = b["y_h2"].cuda().float() * 0.95 + 0.025
                y9 = b["y_beh9"].cuda().long()

                use_jepa = a.jepa_w > 0
                if use_jepa:
                    ctx_mask, tgt_mask = sample_jepa_masks(x.size(0), nt, gh, gw, i, rng, "cuda")
                    with torch.no_grad():
                        with net.enc.disable_adapter():
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                y_tgt = net.enc(pixel_values_videos=x, skip_predictor=True).last_hidden_state
                        y_tgt = F.layer_norm(y_tgt.float(), (y_tgt.size(-1),))
                else:
                    ctx_mask = tgt_mask = y_tgt = None

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    zb, z9, pred = net(x, ctx_mask=ctx_mask, tgt_mask=tgt_mask, skip_predictor=not use_jepa)
                    zb_f, z9_f = zb.float(), z9.float()
                    loss = (
                        F.binary_cross_entropy_with_logits(zb_f, yh2)
                        + 0.5 * F.cross_entropy(z9_f, y9, label_smoothing=0.05)
                    )
                    if use_jepa:
                        tgt = torch.gather(y_tgt, 1, tgt_mask.unsqueeze(-1).expand(-1, -1, y_tgt.size(-1)))
                        loss_jepa = F.smooth_l1_loss(F.layer_norm(pred.float(), (pred.size(-1),)), tgt)
                        loss = loss + a.jepa_w * loss_jepa
                    if teacher_map is not None and a.distill > 0:
                        zt = torch.tensor([teacher_map[cid] for cid in b["clip_id"]], device="cuda", dtype=torch.float32)
                        p_stud = (0.5 * torch.sigmoid(zb_f) + 0.5 * torch.softmax(z9_f, dim=-1)[:, 4:8].sum(-1)).clamp(1e-5, 1.0 - 1e-5)
                        z_stud = torch.logit(p_stud)
                        loss = loss + a.distill * 4.0 * F.binary_cross_entropy_with_logits(z_stud / 2.0, torch.sigmoid(zt / 2.0))

                (loss / a.grad_accum).backward()
                tot += float(loss.detach())
                if (i + 1) % a.grad_accum == 0 or (i + 1) == len(tl):
                    torch.nn.utils.clip_grad_norm_([q for g in opt.param_groups for q in g["params"]], 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)

                if i % 100 == 0 or (a.smoke and i == len(tl) - 1):
                    vram = torch.cuda.max_memory_allocated() / (2 ** 30)
                    print(
                        f"[{a.tag}] f={f} ep={ep+1}/{a.epochs} it={i}/{len(tl)} "
                        f"loss={tot/(i+1):.4f} vram={vram:.1f}G {time.time()-t0:.0f}s",
                        flush=True,
                    )
            log.append({"fold": f, "epoch": ep + 1, "loss": tot / max(1, len(tl)), "seconds": round(time.time() - t0, 1)})
            (out / "train_log.json").write_text(json.dumps(log, indent=1))

        if a.verify_compliance and f == a.folds[0]:
            diff = verify_compliance(net, te, a.frames, hw)
            print(f"[{a.tag}] compliance check (batch=1 vs batched fp32) PASSED max_abs_diff={diff:.3e}", flush=True)

        vpc, vpb, vids = predict(net, vl, hw, "clip_id")
        tpc, tpb, _ = predict(net, te_dl, hw, "id")
        if not a.smoke:
            np.savez_compressed(
                ckpt_npz, va_ids=np.array(vids), va_prob=vpc.astype(np.float32),
                va_prob_bin=vpb.astype(np.float32), te_prob=tpc.astype(np.float32), te_prob_bin=tpb.astype(np.float32),
            )
            state = {k: v.detach().cpu() for k, v in net.state_dict().items() if "lora" in k or not k.startswith("enc.")}
            torch.save({"state": state, "args": vars(a)}, out / f"weights_fold{f}.pt")

        oof_c.loc[vids] = vpc
        oof_b.loc[vids] = vpb
        te_c_list.append(tpc)
        te_b_list.append(tpb)
        del net, opt
        gc.collect()
        torch.cuda.empty_cache()

    if a.smoke:
        print(f"SMOKE OK {a.tag} elapsed={time.time()-t_start:.1f}s", flush=True)
        return

    o_c = oof_c.loc[w.clip_id].to_numpy(dtype=np.float32)
    o_b = oof_b.loc[w.clip_id].to_numpy(dtype=np.float32)
    assert not np.isnan(o_c).any(), "incomplete OOF"
    yt = w.target_h2.to_numpy().astype(np.int64)
    folds_arr = w.fold.to_numpy().astype(np.int64)
    f1_nest, thrs = nested_cv_f1(yt, o_c, folds_arr)
    f1_bin_nest, _ = nested_cv_f1(yt, o_b, folds_arr)
    f1_05 = macro_f1(yt, (o_c >= 0.5).astype(int))
    pd.DataFrame({"clip_id": w.clip_id, "prob": o_c, "prob_bin": o_b}).to_csv(out / "oof.csv", index=False)
    pd.DataFrame({"id": te.id, "prob": np.mean(te_c_list, 0), "prob_bin": np.mean(te_b_list, 0)}).to_csv(out / "test_probs.csv", index=False)
    res = {
        "name": a.tag, "f1_win_nested": f1_nest, "f1_bin_nested": f1_bin_nest, "f1_win_05": f1_05,
        "thrs": [round(t, 4) for t in thrs], "seconds": round(time.time() - t_start, 1), "args": vars(a),
    }
    (out / "result.json").write_text(json.dumps(res, indent=1))
    (out / "DONE").write_text("ok")
    print(f"DONE {a.tag} F1_nest={f1_nest:.4f} F1_05={f1_05:.4f} ({res['seconds']}s)", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    main()
