"""Family `seq`: cross-second sequence models over each video's 1-s windows (per-second labelling).

All five outer-fold models train in lockstep so every epoch reports one pooled OOF metric (coherent ASHA fidelity).
Standardisation statistics are fitted on each outer fold's training videos only.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import decode, load_emb, macro_f1, write_oof
from .tabular import SOURCE_SETS

T_MAX = 20


class SeqNet(nn.Module):
    def __init__(self, din, p):
        super().__init__()
        d = int(p["hidden"])
        self.arch = p["arch"]
        self.inp = nn.Sequential(nn.Dropout(p["input_dropout"]), nn.Linear(din, d), nn.GELU(), nn.Dropout(p["dropout"]))
        L = int(p["layers"])
        if self.arch in ("bigru", "gru"):
            bi = self.arch == "bigru"
            self.core = nn.GRU(d, d, num_layers=L, batch_first=True, bidirectional=bi, dropout=p["dropout"] if L > 1 else 0)
            dout = 2 * d if bi else d
        elif self.arch == "transformer":
            self.pos = nn.Parameter(torch.zeros(1, T_MAX, d))
            layer = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=2 * d, dropout=p["dropout"], batch_first=True,
                                               norm_first=True)
            self.core = nn.TransformerEncoder(layer, num_layers=L)
            dout = d
        elif self.arch == "tcn":
            self.core = nn.ModuleList()
            for _ in range(L):
                for dil in (1, 2, 4):
                    self.core.append(nn.Conv1d(d, d, 3, padding=dil, dilation=dil))
            self.cdrop = nn.Dropout(p["dropout"])
            dout = d
        elif self.arch == "mlp":  # order-free: step features + video mean context (deep-sets)
            self.core = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(p["dropout"]))
            dout = d
        else:
            raise ValueError(self.arch)
        self.step_head = nn.Linear(dout, 1)
        self.att = nn.Linear(dout, 1)
        self.video_head = nn.Linear(dout, 1)
        self.beh_head = nn.Linear(dout, 8)

    def forward(self, x, mask):
        h = self.inp(x)
        if self.arch in ("bigru", "gru"):
            h, _ = self.core(h)
        elif self.arch == "transformer":
            h = self.core(h + self.pos[:, : h.shape[1]], src_key_padding_mask=~mask)
        elif self.arch == "tcn":
            h = h.transpose(1, 2)
            for conv in self.core:
                h = h + self.cdrop(F.gelu(conv(h)))
            h = h.transpose(1, 2)
        else:
            m = mask.unsqueeze(-1).float()
            ctxv = (h * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1)
            h = self.core(torch.cat([h, ctxv.expand_as(h)], -1))
        step = self.step_head(h).squeeze(-1)
        a = self.att(h).squeeze(-1).masked_fill(~mask, -1e4)
        pooled = (torch.softmax(a, 1).unsqueeze(-1) * h).sum(1)
        return step, self.video_head(pooled).squeeze(-1), self.beh_head(pooled)


def build_inputs(ctx, w: pd.DataFrame):
    p = ctx.params
    parts = []
    if p["emb"] != "none":
        parts.append(("emb", load_emb(ctx.inputs, p["emb"])))
    if p["logits"] != "none":
        z = np.clip(w[[f"z_{s}" for s in SOURCE_SETS[p["logits"]]]].to_numpy(np.float32), -8, 8) / 4.0
        parts.append(("logit", z))
    if p["motion"]:
        parts.append(("motion", w[["clip_motion"]].to_numpy(np.float32)))
    sec = w.sec_idx.to_numpy()
    if p["pos"] == "onehot":
        parts.append(("pos", np.eye(T_MAX, dtype=np.float32)[np.minimum(sec, T_MAX - 1)]))
    elif p["pos"] == "scalar":
        parts.append(("pos", np.stack([sec / 10.0, (sec >= 7).astype(np.float32)], 1).astype(np.float32)))
    if not parts:
        raise ValueError("no inputs")
    return parts


def to_videos(w, X, y, beh, vlab):
    vids = w.video_id.unique()
    idx = {v: np.where(w.video_id.to_numpy() == v)[0] for v in vids}
    for v in vids:
        if not (np.diff(w.sec_idx.to_numpy()[idx[v]]) == 1).all():
            raise ValueError("windows not ordered by second")
    return vids, idx


def batchify(rows_list, X, y, yv, beh, aug, rng, noise):
    B = len(rows_list)
    T = max(len(r) for r in rows_list)
    xb = np.zeros((B, T, X.shape[1]), np.float32)
    yb = np.zeros((B, T), np.float32)
    mb = np.zeros((B, T), bool)
    for i, r in enumerate(rows_list):
        if aug:
            lo = rng.integers(0, 2)
            hi = len(r) - rng.integers(0, 2)
            r = r[lo:hi]
        xb[i, : len(r)] = X[r]
        yb[i, : len(r)] = y[r]
        mb[i, : len(r)] = True
    xb = torch.from_numpy(xb)
    if aug and noise > 0:
        xb = xb + noise * torch.randn_like(xb)
    return xb, torch.from_numpy(yb), torch.from_numpy(mb), torch.tensor(yv, dtype=torch.float32), torch.tensor(beh)


def run_seq(ctx, w: pd.DataFrame) -> dict:
    torch.set_num_threads(max(1, int(ctx.spec["resources"]["cpus"])))
    p = ctx.params
    torch.manual_seed(ctx.seed)
    rng = np.random.default_rng(ctx.seed)
    parts = build_inputs(ctx, w)
    y = w.target_h2.to_numpy().astype(np.float32)
    if p["target"] == "h2_ls":
        y = y * 0.9 + 0.05
    vids, idx = to_videos(w, None, y, None, None)
    vfold = w.groupby("video_id").fold.first()
    vlabel = w.groupby("video_id").label.first()
    vbeh = w.groupby("video_id").behavior_id.first()
    epochs = int(ctx.max_steps)
    folds = {}
    for f in range(5):
        tr_rows = (w.fold != f).to_numpy()
        mats = []
        for name, M in parts:
            if name == "emb":  # fold-local standardisation
                mu = M[tr_rows].mean(0)
                sd = M[tr_rows].std(0) + 1e-4
                mats.append((M - mu) / sd)
            else:
                mats.append(M)
        X = np.concatenate(mats, 1).astype(np.float32)
        net = SeqNet(X.shape[1], p)
        opt = torch.optim.AdamW(net.parameters(), lr=p["lr"], weight_decay=p["wd"])
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 0.5 * (1 + math.cos(math.pi * min(e, epochs) / epochs)))
        trv = [v for v in vids if vfold[v] != f]
        vav = [v for v in vids if vfold[v] == f]
        folds[f] = dict(X=X, net=net, opt=opt, sched=sched, trv=trv, vav=vav)
    oof = np.zeros(len(w))
    bs = 16
    for ep in range(1, epochs + 1):
        for f, S in folds.items():
            ctx.check_stop()
            net, opt = S["net"], S["opt"]
            net.train()
            order = rng.permutation(len(S["trv"]))
            for b0 in range(0, len(order), bs):
                vb = [S["trv"][i] for i in order[b0:b0 + bs]]
                xb, yb, mb, yv, beh = batchify([idx[v] for v in vb], S["X"], y, [vlabel[v] for v in vb],
                                               [vbeh[v] for v in vb], p["crop_aug"], rng, p["noise"])
                step, vlog, blog = net(xb, mb)
                loss = F.binary_cross_entropy_with_logits(step[mb], yb[mb])
                if p["aux_video"] > 0:
                    loss = loss + p["aux_video"] * F.binary_cross_entropy_with_logits(vlog, yv)
                if p["aux_beh"] > 0:
                    loss = loss + p["aux_beh"] * F.cross_entropy(blog, beh)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            S["sched"].step()
            net.eval()
            with torch.no_grad():
                for b0 in range(0, len(S["vav"]), 64):
                    vb = S["vav"][b0:b0 + 64]
                    rows = [idx[v] for v in vb]
                    xb, _, mb, _, _ = batchify(rows, S["X"], y, [0] * len(vb), [0] * len(vb), False, rng, 0)
                    step, _, _ = net(xb, mb)
                    pr = torch.sigmoid(step).numpy()
                    for i, r in enumerate(rows):
                        oof[r] = pr[i, : len(r)]
        torch.save({f: S["net"].state_dict() for f, S in folds.items()}, ctx.path("seq_models.pt"))
        ctx.model("seq_models.pt")
        ctx.report(ep, macro_f1(w.target_h2.to_numpy(), (oof >= 0.5).astype(int)))
    rule = {"decode": p["decode"]}
    if p["decode"] == "window":
        rule["wthr"] = 0.5
    else:
        rule.update(agg_start=7, vthr=0.0, onset=7)
    pred = decode(w, oof, rule)
    ctx.save_json("seq_arch.json", {"params": p, "input_parts": [n for n, _ in parts], "epochs": epochs,
                                     "standardisation": "per outer fold, training videos only"})
    ctx.model("seq_arch.json")
    write_oof(ctx, w, oof, pred, rule, {"epochs": epochs})
    return {"validation": ["oof.csv", "decode.json"], "folds": 5}
