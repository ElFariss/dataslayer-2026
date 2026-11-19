"""Video-level aggregation analysis on train OOF + subject/angle clustering check (train & test chains).

Usage: python scripts/07_video_agg_analysis.py OOF_CSV [OOF_CSV ...]
"""
import sys

import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import f1_score


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def video_scores(df, k, how="mean"):
    sub = df[df.sec_idx >= k]
    g = sub.groupby("video_id")["z"]
    return g.mean() if how == "mean" else g.median()


def eval_oof(path):
    df = pd.read_csv(path)
    df["z"] = logit(df["prob"].to_numpy())
    y = df["label"].to_numpy()
    print(f"\n##### {path}  (n={len(df)})")
    print(f"window F1 @0.5 all={f1_score(y, (df.prob >= .5).astype(int), average='macro'):.4f}  "
          f"active(sec>=7)={f1_score(y[df.sec_idx >= 7], (df.prob[df.sec_idx >= 7] >= .5).astype(int), average='macro'):.4f}")
    vmeta = df.groupby("video_id").agg(label=("label", "first"), subject=("subject", "first"), angle=("angle", "first"))
    for k in [0, 4, 6, 7, 8]:
        for how in ["mean", "median"]:
            s = video_scores(df, k, how)
            vm = vmeta.join(s.rename("s"))
            res = []
            for t in [-0.5, -0.25, 0.0, 0.25, 0.5]:
                lab = (vm.s >= t).astype(int)
                pw = df.video_id.map(lab).to_numpy()
                res.append(f"t={t:+.2f}:{f1_score(y, pw, average='macro'):.4f}")
            # group constraint: top-4 per (subject, angle)
            vm["r"] = vm.groupby(["subject", "angle"])["s"].rank(ascending=False, method="first")
            lab4 = (vm.r <= 4).astype(int)
            f4 = f1_score(y, df.video_id.map(lab4).to_numpy(), average="macro")
            print(f"  k>={k} {how:6s} | " + " ".join(res) + f" | top4/group={f4:.4f}")


def cluster_check(feat_path):
    d = torch.load(feat_path, map_location="cpu", weights_only=False)
    tr = torch.nn.functional.normalize(d["train_cls"].float(), dim=1).numpy()
    keys, emb = [], []
    for k, (a, c, _) in d["video_slices"].items():
        keys.append(k)
        emb.append(tr[a:a + c].mean(0))
    emb = np.stack(emb)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    grp = np.array(["_".join(k.split("_")[1:4]) for k in keys])  # subject_N_angle
    Z = linkage(emb, "average", metric="cosine")
    cl = fcluster(Z, t=52, criterion="maxclust")
    pur = pd.crosstab(cl, grp).max(1).sum() / len(grp)
    print(f"\n[train] 416 videos -> 52 clusters | purity vs subject+angle = {pur:.4f}")
    # merge heights: find distance threshold separating groups
    within = []
    for g in np.unique(grp):
        e = emb[grp == g]
        within.append((1 - e @ e.T).max())
    print(f"[train] max within-group cosine dist: p50={np.median(within):.4f} max={np.max(within):.4f}")

    ch = pd.read_csv("artifacts/test_chains.csv")
    te = torch.nn.functional.normalize(d["test_cls"].float(), dim=2).mean(1).numpy()
    idpos = {s: i for i, s in enumerate(d["test_ids"])}
    ch["row"] = ch.id.map(idpos)
    cemb = np.stack([te[g.row.to_numpy()].mean(0) for _, g in ch.groupby("chain_id")])
    cemb /= np.linalg.norm(cemb, axis=1, keepdims=True)
    Zt = linkage(cemb, "average", metric="cosine")
    for nc in [10, 12, 14]:
        clt = fcluster(Zt, t=nc, criterion="maxclust")
        print(f"[test] chains -> {nc} clusters sizes: {sorted(np.bincount(clt)[1:].tolist())}")
    clt = fcluster(Zt, t=float(np.max(within)) * 1.05, criterion="distance")
    print(f"[test] distance-threshold clusters: n={clt.max()} sizes={sorted(np.bincount(clt)[1:].tolist())}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        eval_oof(p)
    cluster_check("artifacts/features/vit_base_patch16_dinov3_lvd1689m__256x448__step3.pt")
