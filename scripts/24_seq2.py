"""Hierarchical temporal model: within-second encoders + cross-second BiLSTM/transformer, 5-fold subject CV.

Per second (1-s window) of a video:
  vjepa : V-JEPA 2 ViT-g per-tubelet token means (8 x 1408)  -> linear + within-second position + attention pooling
  mp    : MediaPipe face/pose/hand features (10 frames x 104) + frame differences -> GRU -> attention pooling
  logits: clean 5-fold H+ LoRA OOF logits (exp1, exp2b), clipped / 4;   pos: one-hot second index
Cross-second: 2-layer BiLSTM or transformer; per-second head (BCE on target_h2) + video and behaviour auxiliary heads.
Fixed epochs (no validation-based selection). Standardisation per outer fold on training videos only.
Writes runs/<name>/{oof.csv,test_probs.csv,result.json}. Test sequences = reconstructed test chains (scripts/08 splitting).
Usage: 24_seq2.py DATA_DIR OUT_DIR NAME --feats vjepa,mp --arch bilstm --seed 11 [--emb sq384]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

T_MAX = 20


def macro_f1(y, p):
    y, p = np.asarray(y).astype(int), np.asarray(p).astype(int)
    out = []
    for c in (0, 1):
        tp = ((p == c) & (y == c)).sum(); fp = ((p == c) & (y != c)).sum(); fn = ((p != c) & (y == c)).sum()
        out.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(out))


def hybrid(w, prob, vthr=0.0):
    z = np.log(np.clip(prob, 1e-6, 1 - 1e-6) / (1 - np.clip(prob, 1e-6, 1 - 1e-6)))
    d = pd.DataFrame({"v": w.video_id.to_numpy(), "s": w.sec_idx.to_numpy(), "z": z})
    vs = d[d.s >= 7].groupby("v").z.mean()
    return ((d.v.map(vs).fillna(-9).to_numpy() >= vthr) & (d.s.to_numpy() >= 7)).astype(int)


def test_chains(path):
    ch = pd.read_csv(path)
    nid = ch.chain_id.max() + 1
    changed = True
    while changed:
        changed = False
        for cid, g in ch.groupby("chain_id"):
            if len(g) >= 25:
                g = g.sort_values("pos")
                cut = g.iloc[5:-5].link_rmse.idxmax()
                cp = ch.loc[cut, "pos"]
                idx = g.index[g.pos >= cp]
                ch.loc[idx, "chain_id"] = nid
                ch.loc[idx, "pos"] -= cp
                nid += 1
                changed = True
                break
    return ch


class FrameBranch(nn.Module):
    """Within-second encoder for a 10-frame stream: value + frame difference -> GRU -> attention pooling."""
    def __init__(self, din, d, drop):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(drop / 2), nn.Linear(2 * din, d), nn.GELU(), nn.Dropout(drop))
        self.gru = nn.GRU(d, d // 2, batch_first=True, bidirectional=True)
        self.att = nn.Linear(d, 1)

    def forward(self, x):  # B,T,10,din
        B, T = x.shape[:2]
        dx = torch.cat([x, x - torch.cat([x[:, :, :1], x[:, :, :-1]], 2)], -1)
        h, _ = self.gru(self.inp(dx).flatten(0, 1))
        a = torch.softmax(self.att(h), 1)
        return (a * h).sum(1).view(B, T, -1)


class Net(nn.Module):
    def __init__(self, a, dv, dm, dx, dd=0, nv=8):
        super().__init__()
        d = a.hidden
        self.use_v, self.use_m = dv > 0, dm > 0
        din = dx
        if self.use_v:
            self.v_in = nn.Sequential(nn.Dropout(a.in_drop), nn.Linear(dv, d), nn.GELU())
            self.v_pos = nn.Parameter(torch.zeros(1, 1, nv, d))
            self.v_att = nn.Linear(d, 1)
            din += d
        if self.use_m:
            self.m_br = FrameBranch(dm, d, a.drop)
            din += d
        self.use_d = dd > 0
        if self.use_d:
            self.d_br = FrameBranch(dd, d, a.drop)
            din += d
        self.fuse = nn.Sequential(nn.Linear(din, d), nn.GELU(), nn.Dropout(a.drop))
        self.arch = a.arch
        if a.arch == "none":   # no cross-second model: each second is scored from its own features only
            self.core = None
        elif a.arch == "bilstm":
            self.core = nn.LSTM(d, d // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=a.drop)
        else:
            self.pos = nn.Parameter(torch.zeros(1, T_MAX, d))
            self.core = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, a.drop, batch_first=True, norm_first=True), 2)
        self.step = nn.Linear(d, 1)
        self.att = nn.Linear(d, 1)
        self.vid = nn.Linear(d, 1)
        self.beh = nn.Linear(d, 8)

    def forward(self, xv, xm, xx, mask, xd=None):
        B, T = xx.shape[:2]
        parts = [xx]
        if self.use_v:
            h = self.v_in(xv) + self.v_pos                       # B,T,8,d
            a = torch.softmax(self.v_att(h), 2)
            parts.append((a * h).sum(2))
        if self.use_m:
            parts.append(self.m_br(xm))
        if self.use_d:
            parts.append(self.d_br(xd))
        h = self.fuse(torch.cat(parts, -1))
        if self.arch == "none":
            pass
        elif self.arch == "bilstm":
            h, _ = self.core(h)
        else:
            h = self.core(h + self.pos[:, :T], src_key_padding_mask=~mask)
        s = self.step(h).squeeze(-1)
        a = self.att(h).squeeze(-1).masked_fill(~mask, -1e4)
        pooled = (torch.softmax(a, 1).unsqueeze(-1) * h).sum(1)
        return s, self.vid(pooled).squeeze(-1), self.beh(pooled)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("name")
    ap.add_argument("--feats", default="vjepa,mp")
    ap.add_argument("--emb", default="sq384")
    ap.add_argument("--arch", default="bilstm")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--drop", type=float, default=0.3)
    ap.add_argument("--in-drop", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--logits", type=int, default=1)
    ap.add_argument("--pseudo", default="none", help="none | sim (add the held-out fold with OOF pseudo-labels: transductive simulation) | deploy (add pseudo-labelled test chains)")
    ap.add_argument("--pseudo-w", type=float, default=0.5)
    ap.add_argument("--rank", type=float, default=0.0, help="weight of a within-group (subject+angle) pairwise ranking loss on video scores; batches = whole groups")
    ap.add_argument("--baseline", type=int, default=0, help="append each second's deviation from its own video's intro mean (sec<7)")
    ap.add_argument("--split3", type=int, default=0, help="use the 3-fold subject split (artifacts/folds3.csv) with frozen features")
    ap.add_argument("--lora3", type=int, default=0, help="add 3-fold LoRA OOF/test logits (vjg, vjgr, dino7b) as inputs; needs --split3 or --vsrc ft")
    ap.add_argument("--pose", default="wilor360", help="feats pose only: DATA/pose/<name>_{train,test}.npz, '+' joins several")
    ap.add_argument("--vj21", default="raw", help="vsrc vj21 only: raw | overlay | poseonly | raw+poseonly (split: both streams as tokens)")
    ap.add_argument("--vsrc", default="frozen", help="frozen | ft (fine-tuned V-JEPA LoRA features, forces the 3-fold split)")
    ap.add_argument("--ctx-center", type=int, default=0, help="ctx only: also append the 8 own-second sq384 tokens (24 tokens)")
    ap.add_argument("--ft-pooled", type=int, default=1, help="ft only: add the pooler output as a 9th within-second token")
    ap.add_argument("--ft-prob", type=int, default=1, help="ft only: add the fine-tuned model's OOF/test logit as an input")
    a = ap.parse_args()
    D, out = Path(a.data), Path(a.out) / a.name
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    w = pd.read_csv(D / "windows.csv")
    te_ids = pd.read_csv(D / "test_ids.csv").iloc[:, 0].to_numpy()
    feats = set(a.feats.split(","))
    NFOLD = 5
    te_sets = 1
    if a.vsrc == "ft" or a.split3:  # 3-fold split shared with the fine-tuned features / 3-fold LoRA members
        f3 = pd.read_csv(D / "folds3.csv").set_index("subject").fold3
        w["fold"] = w.subject.map(f3).astype(int)
        NFOLD = 3
    lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
    X = {"tr": {}, "te": {}}
    if "vjepa" in feats:
        if a.vsrc == "vj21":  # frozen V-JEPA 2.1 ViT-G tokens: 8 time steps x 4 quadrants per window (scripts/37)
            def load_vj21(mode, split, ids_order):
                parts = [np.load(f) for f in sorted((D / "vj21").glob(f"vj21_{mode}_{split}_part*.npz"))]
                ids = np.concatenate([q["ids"] for q in parts]); ft = np.concatenate([q["feat"] for q in parts])
                ft = ft[pd.Series(np.arange(len(ids)), index=ids).loc[ids_order].to_numpy()]
                return ft.reshape(len(ft), -1, ft.shape[-1]).astype(np.float32)        # (N, 32, 1664)
            modes = a.vj21.split("+")
            X["tr"]["v"] = np.concatenate([load_vj21(m, "train", w.clip_id.to_numpy().astype(str)) for m in modes], 1)
            X["te"]["v"] = np.concatenate([load_vj21(m, "test", te_ids.astype(str)) for m in modes], 1)
        elif a.vsrc == "ctx":  # frozen V-JEPA with 2-s context: 16 tubelet tokens per window (scripts/31), 5-fold
            def load_ctx(split, ids_order):
                parts = [np.load(f) for f in sorted((D / "ctx").glob(f"ctx_{split}_part*.npz"))]
                ids = np.concatenate([q["ids"] for q in parts]); tm = np.concatenate([q["tmean"] for q in parts])
                return tm[pd.Series(np.arange(len(ids)), index=ids).loc[ids_order].to_numpy()].astype(np.float32)
            X["tr"]["v"] = load_ctx("train", w.clip_id.to_numpy())
            X["te"]["v"] = load_ctx("test", te_ids)
            if a.ctx_center:
                X["tr"]["v"] = np.concatenate([X["tr"]["v"], np.load(D / f"train_{a.emb}_tmean.npy").astype(np.float32)], 1)
                X["te"]["v"] = np.concatenate([X["te"]["v"], np.load(D / f"test_{a.emb}_tmean.npy").astype(np.float32)], 1)
        elif a.vsrc == "ft":
            ft = np.load(D / "ft/ft_train.npz")
            assert (ft["ids"] == w.clip_id.to_numpy()).all()
            tok = [ft["tmean"].astype(np.float32)] + ([ft["pooled"].astype(np.float32)[:, None]] if a.ft_pooled else [])
            X["tr"]["v"] = np.concatenate(tok, 1)
            tes = []
            for k in range(3):
                t = np.load(D / f"ft/ft_test_{k}.npz")
                ri = pd.Series(np.arange(len(t["ids"])), index=t["ids"]).loc[te_ids].to_numpy()
                tk = [t["tmean"][ri].astype(np.float32)] + ([t["pooled"][ri].astype(np.float32)[:, None]] if a.ft_pooled else [])
                tes.append(np.concatenate(tk, 1))
            X["te"]["v"] = np.stack(tes)          # (3, N, tokens, 1408): one test feature set per fold model
            te_sets = 3
        else:
            embs = ["sq384", "rect"] if a.emb == "both" else [a.emb]  # both: concatenate the two V-JEPA views per tubelet
            X["tr"]["v"] = np.concatenate([np.load(D / f"train_{e}_tmean.npy").astype(np.float32) for e in embs], -1)
            X["te"]["v"] = np.concatenate([np.load(D / f"test_{e}_tmean.npy").astype(np.float32) for e in embs], -1)
    if "mp" in feats:
        mtr, mte = np.load(D / "mp_train.npz"), np.load(D / "mp_test.npz")
        assert (mtr["ids"] == w.clip_id.to_numpy()).all()
        mi = pd.Series(np.arange(len(mte["ids"])), index=mte["ids"]).loc[te_ids].to_numpy()
        X["tr"]["m"], X["te"]["m"] = mtr["feat"], mte["feat"][mi]
    if "sig" in feats:  # 30 fps engineered behaviour signals (scripts/35): head direction vs intro, finger-wrist contact, wrists
        assert "dino" not in feats, "sig and dino share the extra frame-branch slot"
        st, se = np.load(D / "sig_train.npz"), np.load(D / "sig_test.npz")
        assert (st["ids"] == w.clip_id.to_numpy().astype(str)).all() and (se["ids"] == te_ids.astype(str)).all()
        X["tr"]["d"], X["te"]["d"] = st["feat"].astype(np.float32), se["feat"].astype(np.float32)
    if "pose" in feats:  # 16-frame pose-feature streams (scripts/42: WiLoR 3D hands, ...), '+'-joined names concatenated
        assert "dino" not in feats and "sig" not in feats, "pose uses the extra frame-branch slot"
        trs, tes = [], []
        for nm in a.pose.split("+"):
            pt, pe = np.load(D / "pose" / f"{nm}_train.npz"), np.load(D / "pose" / f"{nm}_test.npz")
            assert (pt["ids"].astype(str) == w.clip_id.to_numpy().astype(str)).all() and (pe["ids"].astype(str) == te_ids.astype(str)).all()
            trs.append(pt["feat"].astype(np.float32)); tes.append(pe["feat"].astype(np.float32))
        X["tr"]["d"], X["te"]["d"] = np.concatenate(trs, -1), np.concatenate(tes, -1)
    if "dino" in feats:
        cache = D / "dino_hplus_win10.npz"
        if not cache.exists():
            dd = torch.load(D / "hplus_step3.pt", map_location="cpu", weights_only=False)
            trf = torch.cat([dd["train_cls"], dd["train_patch"]], 1).numpy()
            out_tr = np.zeros((len(w), 10, trf.shape[1]), np.float16)
            for i, r in enumerate(w.itertuples()):
                st, cnt, _ = dd["video_slices"][r.video_id]
                k0 = -(-(int(r.start_frame) - 1) // 3)          # first sampled frame (1 + 3k) inside the window
                ks = np.minimum(np.arange(k0, k0 + 10), cnt - 1)
                out_tr[i] = trf[st + ks]
            tef = torch.cat([dd["test_cls"], dd["test_patch"]], 2).numpy()
            ri = pd.Series(np.arange(len(dd["test_ids"])), index=dd["test_ids"]).loc[te_ids].to_numpy()
            np.savez(cache, tr=out_tr, te=tef[ri].astype(np.float16))
        z = np.load(cache)
        X["tr"]["d"], X["te"]["d"] = z["tr"].astype(np.float32), z["te"].astype(np.float32)
    ch = test_chains(D / "test_chains.csv")
    pos_te = ch.set_index("id").pos.loc[te_ids].to_numpy()
    if a.baseline:  # per-video intro baseline: train = video's sec<7 windows; test = chain's pos<7 windows (fragments: chain mean)
        tr_groups = [np.where(w.video_id.to_numpy() == v)[0] for v in w.video_id.unique()]
        tr_intro = [g[w.sec_idx.to_numpy()[g] < 7] for g in tr_groups]
        idx_te = pd.Series(np.arange(len(te_ids)), index=te_ids)
        te_groups, te_intro = [], []
        for _, g in ch.groupby("chain_id"):
            r = idx_te.loc[g.id].to_numpy()
            intro = r[g.pos.to_numpy() < 7] if len(g) >= 12 else r
            te_groups.append(r); te_intro.append(intro if len(intro) else r)
        def add_delta(arr, groups, intros, te_multi=False):
            base = np.zeros_like(arr)
            for g, i in zip(groups, intros):
                if te_multi:
                    base[:, g] = arr[:, i].mean(1, keepdims=True)
                else:
                    base[g] = arr[i].mean(0, keepdims=True)
            return np.concatenate([arr, arr - base], -1)
        for k in ("v", "m"):
            if k in X["tr"]:
                X["tr"][k] = add_delta(X["tr"][k], tr_groups, tr_intro)
                X["te"][k] = add_delta(X["te"][k], te_groups, te_intro, te_multi=(k == "v" and X["te"][k].ndim == 4))
    zt = np.stack([lg(np.load(D / "exp1_dinov3_lora_test_probs.npy")), lg(np.load(D / "exp2b_dinov3_lora_temporal_test_probs.npy"))], 1)
    oh = lambda s: np.eye(T_MAX, dtype=np.float32)[np.minimum(s, T_MAX - 1)]
    xx_tr = [oh(w.sec_idx.to_numpy())]
    xx_te = [oh(pos_te)]
    if a.logits:
        xx_tr.append(np.clip(w[["z_exp1", "z_exp2b"]].to_numpy(np.float32), -8, 8) / 4)
        xx_te.append(np.clip(zt.astype(np.float32), -8, 8) / 4)
    if a.vsrc == "ft" and a.ft_prob:
        ftp = np.load(D / "ft/ft_train.npz")["prob"]
        xx_tr.append((np.clip(lg(ftp), -8, 8) / 4)[:, None].astype(np.float32))
        tp = np.mean([pd.Series(np.load(D / f"ft/ft_test_{k}.npz")["prob"], index=np.load(D / f"ft/ft_test_{k}.npz")["ids"]).loc[te_ids].to_numpy()
                      for k in range(3)], 0)   # test: mean over fold models (the seq model sees one value per window)
        xx_te.append((np.clip(lg(tp), -8, 8) / 4)[:, None].astype(np.float32))
    if a.lora3:
        assert NFOLD == 3, "3-fold LoRA logits are only out-of-fold under the 3-fold split"
        for tag in ("vjg_lora3", "vjg_lora3_rect_s22", "dino7b_lora3"):
            o = pd.read_csv(D / "lora3" / tag / "oof.csv").set_index("clip_id").loc[w.clip_id, "prob"].to_numpy()
            t = pd.read_csv(D / "lora3" / tag / "test_probs.csv").set_index("id").loc[te_ids, "prob"].to_numpy()
            xx_tr.append((np.clip(lg(o), -8, 8) / 4)[:, None].astype(np.float32))
            xx_te.append((np.clip(lg(t), -8, 8) / 4)[:, None].astype(np.float32))
    X["tr"]["x"], X["te"]["x"] = np.concatenate(xx_tr, 1), np.concatenate(xx_te, 1)
    y = w.target_h2.to_numpy().astype(np.float32)
    vids = list(w.video_id.unique())
    vrows = {v: np.where(w.video_id.to_numpy() == v)[0] for v in vids}
    vfold = w.groupby("video_id").fold.first()
    vlab = w.groupby("video_id").label.first()
    vbeh = w.groupby("video_id").behavior_id.first()
    te_rows = [np.array([np.where(te_ids == i)[0][0] for i in g.sort_values("pos").id]) for _, g in ch.groupby("chain_id")]
    oof = np.zeros(len(w))
    te_prob = np.zeros(len(te_ids))
    t0 = time.time()
    for f in range(NFOLD):
        trm = (w.fold != f).to_numpy()
        S = {}
        for k in ("v", "m", "d"):
            if k in X["tr"]:
                A = X["tr"][k][trm].reshape(-1, X["tr"][k].shape[-1])
                mu, sd = A.mean(0), A.std(0) + 1e-3
                S[k] = (np.nan_to_num((X["tr"][k] - mu) / sd), np.nan_to_num((X["te"][k] - mu) / sd))
                if k == "v" and te_sets > 1:
                    S[k] = (S[k][0], S[k][1])  # test kept as (sets, N, tokens, D)
        dv = X["tr"]["v"].shape[-1] if "v" in S else 0
        dm = X["tr"]["m"].shape[-1] if "m" in S else 0
        dd_ = X["tr"]["d"].shape[-1] if "d" in S else 0
        nv = X["tr"]["v"].shape[1] if "v" in S else 8
        net = Net(a, dv, dm, X["tr"]["x"].shape[1], dd_, nv).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 0.5 * (1 + math.cos(math.pi * min(e, a.epochs) / a.epochs)))
        trv = [v for v in vids if vfold[v] != f]
        vav = [v for v in vids if vfold[v] == f]
        rng = np.random.default_rng(a.seed + f)

        def batch(rows_list, split, aug, tset=0):
            B, T = len(rows_list), max(len(r) for r in rows_list)
            def pad(arr, shape_tail):
                o = np.zeros((B, T, *shape_tail), np.float32)
                for i, r in enumerate(rows_list):
                    o[i, :len(r)] = arr[r]
                return torch.from_numpy(o).to(dev)
            i = 0 if split == "tr" else 1
            if "v" in S:
                V = S["v"][i][tset] if (split == "te" and te_sets > 1) else S["v"][i]
                xv = pad(V, V.shape[1:])
            else:
                xv = torch.zeros(B, T, 1, device=dev)
            xm = pad(S["m"][i], S["m"][i].shape[1:]) if "m" in S else torch.zeros(B, T, 1, device=dev)
            xx = pad(X[split]["x"], X[split]["x"].shape[1:])
            xd = pad(S["d"][i], S["d"][i].shape[1:]) if "d" in S else None
            mask = torch.zeros(B, T, dtype=torch.bool, device=dev)
            for j, r in enumerate(rows_list):
                mask[j, :len(r)] = True
            if aug:
                xv = xv + 0.1 * torch.randn_like(xv)
                xm = xm + 0.1 * torch.randn_like(xm)
                if xd is not None:
                    xd = xd + 0.1 * torch.randn_like(xd)
            return xv, xm, xx, mask, xd

        ps_seqs = []
        if a.pseudo == "sim":
            ps_y = pd.read_csv(D / "pseudo_train.csv").set_index("clip_id").loc[w.clip_id, "label"].to_numpy().astype(np.float32)
            ps_seqs = [("tr", vrows[v]) for v in vav]
        elif a.pseudo == "deploy":
            ps_y = pd.read_csv(D / "pseudo_test.csv").set_index("id").loc[te_ids, "label"].to_numpy().astype(np.float32)
            ps_seqs = [("te", r) for r in te_rows if len(r) >= 12]
        vgroup = w.groupby("video_id").apply(lambda g: g.subject.iloc[0] + "|" + g.angle.iloc[0])
        tr_groups = {}
        for v in trv:
            tr_groups.setdefault(vgroup[v], []).append(v)
        gkeys = list(tr_groups)
        for ep in range(a.epochs):
            net.train()
            if a.rank > 0:  # batches of 2 whole groups (16 videos) so every cheat/normal pair of a group is in one batch
                gperm = rng.permutation(len(gkeys))
                batches = [sum((tr_groups[gkeys[i]] for i in gperm[b0:b0 + 2]), []) for b0 in range(0, len(gperm), 2)]
            else:
                order = rng.permutation(len(trv))
                batches = [[trv[i] for i in order[b0:b0 + 16]] for b0 in range(0, len(order), 16)]
            for vb in batches:
                rl = []
                for v in vb:
                    r = vrows[v]
                    lo, hi = rng.integers(0, 2), len(r) - rng.integers(0, 2)
                    rl.append(r[lo:hi])
                xv, xm, xx, mask, xd = batch(rl, "tr", True)
                yb = torch.zeros(len(rl), mask.shape[1], device=dev)
                for j, r in enumerate(rl):
                    yb[j, :len(r)] = torch.from_numpy(y[r])
                s, vl, bl = net(xv, xm, xx, mask, xd)
                loss = (F.binary_cross_entropy_with_logits(s[mask], yb[mask])
                        + 0.5 * F.binary_cross_entropy_with_logits(vl, torch.tensor([float(vlab[v]) for v in vb], device=dev))
                        + 0.3 * F.cross_entropy(bl, torch.tensor([int(vbeh[v]) for v in vb], device=dev)))
                if a.rank > 0:
                    sm = torch.zeros_like(mask)
                    for j, r in enumerate(rl):
                        sm[j, :len(r)] = torch.from_numpy(w.sec_idx.to_numpy()[r] >= 7).to(dev)
                    vs = (s * sm).sum(1) / sm.sum(1).clamp(min=1)          # video score = mean step logit over sec >= 7
                    lab_ = torch.tensor([float(vlab[v]) for v in vb], device=dev)
                    grp_ = [vgroup[v] for v in vb]
                    same = torch.tensor([[gi == gj for gj in grp_] for gi in grp_], device=dev)
                    pair = same & (lab_[:, None] == 1) & (lab_[None, :] == 0)
                    if pair.any():
                        diff = vs[:, None] - vs[None, :]
                        loss = loss + a.rank * F.softplus(-diff[pair]).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            if ps_seqs:  # pseudo-labelled sequences: per-second BCE + video BCE, down-weighted
                pp = rng.permutation(len(ps_seqs))
                for b0 in range(0, len(pp), 16):
                    chunk = [ps_seqs[i] for i in pp[b0:b0 + 16]]
                    split = chunk[0][0]
                    rl = []
                    for _, r in chunk:
                        lo, hi = rng.integers(0, 2), len(r) - rng.integers(0, 2)
                        rl.append(r[lo:hi])
                    ts = int(rng.integers(0, te_sets)) if split == "te" else 0
                    xv, xm, xx, mask, xd = batch(rl, split, True, ts)
                    yb = torch.zeros(len(rl), mask.shape[1], device=dev)
                    for j, r in enumerate(rl):
                        yb[j, :len(r)] = torch.from_numpy(ps_y[r])
                    s_, vl_, _ = net(xv, xm, xx, mask, xd)
                    yv = torch.tensor([float(ps_y[r].max()) for r in rl], device=dev)
                    loss = a.pseudo_w * (F.binary_cross_entropy_with_logits(s_[mask], yb[mask]) + 0.5 * F.binary_cross_entropy_with_logits(vl_, yv))
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
            sch.step()
        net.eval()
        with torch.no_grad():
            for b0 in range(0, len(vav), 64):
                rl = [vrows[v] for v in vav[b0:b0 + 64]]
                s, _, _ = net(*batch(rl, "tr", False))
                p = torch.sigmoid(s).cpu().numpy()
                for j, r in enumerate(rl):
                    oof[r] = p[j, :len(r)]
            for ts in range(te_sets):
                for b0 in range(0, len(te_rows), 64):
                    rl = te_rows[b0:b0 + 64]
                    s, _, _ = net(*batch(rl, "te", False, ts))
                    p = torch.sigmoid(s).cpu().numpy()
                    for j, r in enumerate(rl):
                        te_prob[r] += p[j, :len(r)] / (NFOLD * te_sets)
        print(f"[{a.name}] fold {f} done {time.time() - t0:.0f}s", flush=True)
    yt = w.target_h2.to_numpy()
    res = {"name": a.name, "args": vars(a), "f1_hybrid_0": macro_f1(yt, hybrid(w, oof)),
           "f1_window": macro_f1(yt, (oof >= 0.5).astype(int)), "seconds": time.time() - t0}
    pd.DataFrame({"clip_id": w.clip_id, "prob": oof}).to_csv(out / "oof.csv", index=False)
    pd.DataFrame({"id": te_ids, "prob": te_prob}).to_csv(out / "test_probs.csv", index=False)
    (out / "result.json").write_text(json.dumps(res))
    print(json.dumps({k: res[k] for k in ("name", "f1_hybrid_0", "f1_window", "seconds")}), flush=True)


if __name__ == "__main__":
    main()
