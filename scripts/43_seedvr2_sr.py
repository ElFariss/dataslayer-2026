"""SeedVR2-3B (one-step diffusion restoration, ByteDance-Seed, Apache-2.0) fine-tuned as a 2x super-resolver for this
dataset: input = our 640x360 JPEG frames (exactly the test-frame degradation), target = the original 1280x720 video frame.

Subcommands (run with the .venv_seedvr env; SEEDVR = the cloned ByteDance-Seed/SeedVR repo with ckpts/):
  prep   --pool DIR                   decode HR training frames (24 per train video) from the original .MOV files
  train  --fold K|all --steps N       LoRA (rank 32) on the DiT attention/MLP linears; one-step x0 prediction with a
                                      latent L1 loss. Folds = artifacts/folds3.csv subjects: fold K's subjects are held
                                      out, so their frames are only ever super-resolved by a model that never saw them.
                                      Logs PSNR on held-out crops (step 0 = the off-the-shelf model, plus bicubic).
  infer  --fold K --split train|test  SR of person crops (384x352 LR -> 768x704) of the 16 sampled frames per window;
                                      train windows of fold-K subjects only (test: any fold's model). Writes JPEGs
                                      OUT/<id>/<k>.jpg for scripts/41 (--res sr).
No adversarial loss: we want the faithful (regression-like) solution, not invented fingers.
"""
import argparse
import math
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

REL = np.linspace(0, 29, 16).astype(int)
CROP_W, CROP_H = 384, 352            # LR person crop (multiple of 8 -> HR multiple of 16)


# ----------------------------------------------------------------------------------------------------- SeedVR runner
def setup(seedvr):
    os.environ.setdefault("RANK", "0"); os.environ.setdefault("LOCAL_RANK", "0"); os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ.setdefault("MASTER_PORT", str(29500 + random.randint(0, 999)))
    shim = Path(__file__).resolve().parent / "seedvr_shim"
    sys.path[:0] = [str(seedvr), str(shim)]
    os.chdir(seedvr)
    from omegaconf import OmegaConf
    from common.config import load_config
    from common.distributed import init_torch
    from projects.video_diffusion_sr.infer import VideoDiffusionInfer
    import models.dit_v2.nadit as nd
    from torch.utils.checkpoint import checkpoint

    def gc(module, *args, enabled, **kwargs):     # released code ships a no-op stub
        return checkpoint(module, *args, use_reentrant=False, **kwargs) if enabled else module(*args, **kwargs)
    nd.gradient_checkpointing = gc
    cfg = load_config("./configs_3b/main.yaml")
    r = VideoDiffusionInfer(cfg)
    OmegaConf.set_readonly(r.config, False)
    init_torch(cudnn_benchmark=False)
    r.configure_dit_model(device="cuda", checkpoint="./ckpts/seedvr2_ema_3b.pth")
    r.configure_vae_model()
    if hasattr(r.vae, "set_memory_limit"):
        r.vae.set_memory_limit(**r.config.vae.memory_limit)
    r.config.diffusion.cfg.scale = 1.0
    r.config.diffusion.timesteps.sampling.steps = 1
    r.configure_diffusion()
    r.dit.to(torch.bfloat16)
    r.pos = torch.load("./ckpts/pos_emb.pt").cuda()
    return r


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=32, alpha=32):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.randn(r, base.in_features, dtype=torch.float32) / math.sqrt(base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        self.s = alpha / r

    def forward(self, x):
        return self.base(x) + (F.linear(F.linear(x.float(), self.a), self.b) * self.s).to(x.dtype)


def add_lora(dit, r=32):
    names = [n for n, m in dit.named_modules() if isinstance(m, nn.Linear) and n.startswith("blocks.")
             and (".attn." in n or ".mlp." in n)]
    for n in names:
        parent, attr = dit.get_submodule(n.rsplit(".", 1)[0]), n.rsplit(".", 1)[1]
        setattr(parent, attr, LoRALinear(getattr(parent, attr), r).cuda())
    for p in dit.parameters():
        p.requires_grad_(False)
    lora = {n: p for n, p in dit.named_parameters() if n.endswith(".a") or n.endswith(".b")}
    for p in lora.values():
        p.requires_grad_(True)
    print(f"LoRA on {len(names)} linears, {sum(p.numel() for p in lora.values()) / 1e6:.1f}M params", flush=True)
    return lora


def to_m11(rgb_u8):  # H,W,3 uint8 -> 3,1,H,W in [-1, 1] (the c t h w layout vae_encode expects)
    return (torch.from_numpy(rgb_u8).cuda().permute(2, 0, 1).float() / 127.5 - 1).unsqueeze(1)


def cond_input(lr_u8, hw):
    """LR crop -> bicubic to the HR size (SeedVR2's own AreaResize upsampling is bicubic) -> [-1, 1] (3,1,H,W)."""
    up = F.interpolate(torch.from_numpy(lr_u8).cuda().permute(2, 0, 1)[None].float(), size=hw, mode="bicubic",
                       align_corners=False).clamp(0, 255)[0]
    return (up / 127.5 - 1).unsqueeze(1)


def one_step(r, cond_lat, seed=None):
    """cond_lat: list of (1,h,w,16) latents -> flat x0 prediction (L,16) and shapes."""
    from models.dit_v2 import na
    g = torch.Generator(device="cuda").manual_seed(seed) if seed is not None else None
    noises = [torch.randn(c.shape, device="cuda", dtype=c.dtype, generator=g) for c in cond_lat]
    conds = [r.get_condition(n, latent_blur=c, task="sr") for n, c in zip(noises, cond_lat)]
    x, shp = na.flatten(noises)
    cc, _ = na.flatten(conds)
    txt, tshp = na.flatten([r.pos] * len(cond_lat))
    with torch.autocast("cuda", torch.bfloat16):
        v = r.dit(vid=torch.cat([x, cc], -1).to(torch.bfloat16), txt=txt.to(torch.bfloat16), vid_shape=shp,
                  txt_shape=tshp, timestep=torch.full((len(cond_lat),), 1000.0, device="cuda")).vid_sample
    return x.float() - v.float(), shp                  # v_lerp at t = T:  x0 = x_T - v


def decode(r, x0, shp):
    from models.dit_v2 import na
    out = []
    for s in r.vae_decode(na.unflatten(x0.to(torch.bfloat16), shp)):
        s = s if s.ndim == 3 else s[:, 0]
        out.append(((s.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy())
    return out


def psnr(a, b):
    return float(10 * np.log10(255 ** 2 / max(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2), 1e-6)))


# ------------------------------------------------------------------------------------------------------------- prep
def cmd_prep(a):
    import av
    f = pd.read_csv(a.folds_csv)
    pool = Path(a.pool)
    rows = []
    for r in f.itertuples():
        mov = r.path.replace(a.faris_data, a.videos_root)
        want = set(np.linspace(1, int(r.extracted_frames), 24).astype(int).tolist())
        d = pool / r.video_id
        d.mkdir(parents=True, exist_ok=True)
        with av.open(mov) as c:
            c.streams.video[0].thread_type = "AUTO"
            for k, fr in enumerate(c.decode(video=0), start=1):
                if k in want:
                    cv2.imwrite(str(d / f"{k:04d}.jpg"), cv2.cvtColor(fr.to_ndarray(format="rgb24"), cv2.COLOR_RGB2BGR),
                                [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    rows.append((r.video_id, r.subject, k, str(d / f"{k:04d}.jpg"),
                                 str(Path(a.frames_root) / r.frames_dir.split("data_frames/", 1)[1] / f"{k:04d}.jpg")))
                if k >= max(want):
                    break
        print("prep", r.video_id, flush=True)
    pd.DataFrame(rows, columns=["video_id", "subject", "frame", "hr", "lr"]).to_csv(pool / "pool.csv", index=False)
    print("PREP_DONE", len(rows), flush=True)


# ------------------------------------------------------------------------------------------------------------ train
def rgb(p):
    return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)


def sample_crop(row, rng, hr_size=512):
    hr, lr = rgb(row.hr), rgb(row.lr)
    H, W = hr.shape[:2]
    y = int(rng.integers(0, (H - hr_size) // 2 + 1)) * 2
    x = int(rng.integers(0, (W - hr_size) // 2 + 1)) * 2
    return lr[y // 2:(y + hr_size) // 2, x // 2:(x + hr_size) // 2], hr[y:y + hr_size, x:x + hr_size]


def cmd_train(a):
    pool = pd.read_csv(Path(a.pool) / "pool.csv")
    f3 = pd.read_csv(a.folds3).drop_duplicates("subject").set_index("subject").fold3
    pool["f3"] = pool.subject.map(f3)
    tr = pool if a.fold == "all" else pool[pool.f3 != int(a.fold)]
    va = pool[pool.f3 == (0 if a.fold == "all" else int(a.fold))].sample(16, random_state=0)
    out = Path(a.out) / f"fold{a.fold}"
    out.mkdir(parents=True, exist_ok=True)
    r = setup(a.seedvr)
    rng = np.random.default_rng(a.seed)
    vcrops = [sample_crop(row, np.random.default_rng(i)) for i, row in enumerate(va.itertuples())]

    def evaluate(step):
        r.dit.eval()
        ps, pb = [], []
        with torch.no_grad():
            for lr, hr in vcrops:
                lat = r.vae_encode([cond_input(lr, hr.shape[:2])])
                x0, shp = one_step(r, lat, seed=0)
                sr = decode(r, x0, shp)[0]
                bic = cv2.resize(lr, hr.shape[1::-1], interpolation=cv2.INTER_CUBIC)
                ps.append(psnr(sr, hr)); pb.append(psnr(bic, hr))
        print(f"EVAL step {step} psnr_sr {np.mean(ps):.2f} psnr_bicubic {np.mean(pb):.2f}", flush=True)
        r.dit.train()

    evaluate(0)
    lora = add_lora(r.dit)
    r.dit.set_gradient_checkpointing(True)
    r.dit.train()
    opt = torch.optim.AdamW(lora.values(), lr=a.lr, weight_decay=0.0)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
    rows = list(tr.itertuples())
    t0 = time.time()
    for step in range(1, a.steps + 1):
        crops = [sample_crop(rows[int(rng.integers(len(rows)))], rng) for _ in range(a.bs)]
        with torch.no_grad():
            cl = r.vae_encode([cond_input(lr, hr.shape[:2]) for lr, hr in crops])
            tl = r.vae_encode([to_m11(hr) for _, hr in crops])
        from models.dit_v2 import na
        tgt, _ = na.flatten(tl)
        x0, _ = one_step(r, cl)
        loss = F.l1_loss(x0, tgt.float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora.values(), 1.0)
        opt.step(); sch.step()
        if step % 50 == 0:
            print(f"step {step}/{a.steps} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            evaluate(step)
            torch.save({k: v.detach().cpu() for k, v in lora.items()}, out / "lora.pt")
    print("TRAIN_DONE", flush=True)


# ------------------------------------------------------------------------------------------------------------ infer
def crop_box(mp16_win):
    """One crop per window: horizontally centred on the median body centre (MediaPipe pose, visible joints 0-22)."""
    P = mp16_win[:, :132].astype(np.float32).reshape(16, 33, 4)
    vis = P[:, :23, 3] > 0.5
    xs = P[:, :23, 0][vis]
    cx = float(np.median(xs)) * 640 if xs.size else 320.0
    x0 = int(np.clip(round(cx - CROP_W / 2), 0, 640 - CROP_W)) // 2 * 2
    return x0, 4


def cmd_infer(a):
    r = setup(a.seedvr)
    if a.fold != "none":
        lora = add_lora(r.dit)
        sd = torch.load(Path(a.out) / f"fold{a.fold}" / "lora.pt")
        for k, v in lora.items():
            v.data.copy_(sd[k].cuda())
    r.dit.eval()
    w = pd.read_csv(a.windows)
    mp = np.load(Path(a.mp16) / f"mp16_{a.split}.npz")
    mi = pd.Series(np.arange(len(mp["ids"])), index=mp["ids"].astype(str))
    if a.split == "train":
        f3 = pd.read_csv(a.folds3).drop_duplicates("subject").set_index("subject").fold3
        if a.ids_file:   # explicit window list (e.g. the windows left over when a job moved hosts)
            keep = set(pd.read_csv(a.ids_file, header=None)[0].astype(str))
            w = w[w.clip_id.astype(str).isin(keep)]
        elif a.fold not in ("all", "none"):
            w = w[w.subject.map(f3) == int(a.fold)]
        ids = w.clip_id.astype(str).tolist()
        items = [[str(Path(a.frames_root) / rr.frames_dir.split("data_frames/", 1)[1] /
                      f"{min(int(rr.total_frames), int(rr.start_frame) + int(k)):04d}.jpg") for k in REL] for rr in w.itertuples()]
    else:
        ids = sorted(p.name for p in Path(a.test_root).iterdir())
        items = []
        for t in ids:
            fs = sorted(str(p) for p in (Path(a.test_root) / t).glob("*.jpg"))
            items.append([fs[i] for i in np.linspace(0, len(fs) - 1, 16).astype(int)])
    sel = list(range(a.part, len(ids), a.nparts))
    outd = Path(a.sr_out)
    t0, n = time.time(), 0
    for j, i in enumerate(sel):
        d = outd / ids[i]
        if (d / "15.jpg").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        x0c, y0c = crop_box(mp["feat"][mi[ids[i]]])
        lrs = [rgb(p)[y0c:y0c + CROP_H, x0c:x0c + CROP_W] for p in items[i]]
        with torch.no_grad():
            for b0 in range(0, 16, a.bs):
                lat = r.vae_encode([cond_input(lr, (2 * CROP_H, 2 * CROP_W)) for lr in lrs[b0:b0 + a.bs]])
                x0, shp = one_step(r, lat, seed=1234 + b0)
                for k, im in enumerate(decode(r, x0, shp)):
                    cv2.imwrite(str(d / f"{b0 + k:02d}.jpg"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        (d / "crop.txt").write_text(f"{x0c} {y0c} {CROP_W} {CROP_H}")
        n += 1
        if j % 50 == 0:
            print(f"infer {a.split} fold{a.fold} part{a.part} {j}/{len(sel)} {time.time() - t0:.0f}s ({(time.time() - t0) / max(n, 1):.2f}s/window)", flush=True)
    print("INFER_DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "train", "infer"])
    ap.add_argument("--seedvr", default="/tmp/ds4-faris/seedvr")
    ap.add_argument("--pool", default="/tmp/ds4-faris/sr_pool")
    ap.add_argument("--out", default="/tmp/ds4-faris/sr_runs")
    ap.add_argument("--sr-out", default="")
    ap.add_argument("--folds-csv", default="/tmp/ds4-faris/ds4/artifacts/folds.csv")
    ap.add_argument("--folds3", default="/tmp/ds4-faris/seqdata/folds3.csv")
    ap.add_argument("--windows", default="/tmp/ds4-faris/seqdata/windows.csv")
    ap.add_argument("--frames-root", default="/tmp/ds4-faris/ds4/data_frames")
    ap.add_argument("--test-root", default="/tmp/ds4-faris/kagglehub/competitions/data-slayer-4/test")
    ap.add_argument("--videos-root", default="/tmp/ds4-faris/kagglehub/competitions/data-slayer-4")
    ap.add_argument("--faris-data", default="/home/fariselhakim/.cache/kagglehub/competitions/data-slayer-4")
    ap.add_argument("--mp16", default="/tmp/ds4-faris/mp16")
    ap.add_argument("--fold", default="0")
    ap.add_argument("--ids-file", default="")
    ap.add_argument("--split", default="train")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for k in ("pool", "out", "sr_out", "folds_csv", "folds3", "windows", "frames_root", "test_root", "videos_root", "mp16"):
        if getattr(a, k):
            setattr(a, k, str(Path(getattr(a, k)).resolve()))
    {"prep": cmd_prep, "train": cmd_train, "infer": cmd_infer}[a.cmd](a)


if __name__ == "__main__":
    main()
