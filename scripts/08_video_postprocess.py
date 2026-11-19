"""Video-level post-processing: aggregate window logits over reconstructed test chains (source videos).

Usage: python scripts/08_video_postprocess.py NAME OOF_CSV TEST_PROBS_NPY
Writes submissions/sub_{NAME}_vid.csv (threshold on video mean logit) and
       submissions/sub_{NAME}_vidgrp.csv (top-half cheat per subject+angle cluster), plus a json report.
k (first second used) and t (logit threshold) are tuned on train OOF by window-level macro-F1 over ALL windows.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import f1_score

NAME, OOF, TEP = sys.argv[1], sys.argv[2], sys.argv[3]
KS = [0, 2, 4, 5, 6, 7]
TS = np.round(np.linspace(-1.0, 1.0, 21), 2)
MIN_ACTIVE = 4  # if a chain has fewer than this many windows at pos>=k, use all windows
FEAT = "artifacts/features/vit_base_patch16_dinov3_lvd1689m__256x448__step3.pt"


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def vid_score(z, pos, k):
    m = pos >= k
    return z[m].mean() if m.sum() >= MIN_ACTIVE else z.mean()


# ---------------- tune on train OOF ----------------
oof = pd.read_csv(OOF)
oof["z"] = logit(oof["prob"].to_numpy())
y = oof["label"].to_numpy()
win_f1 = f1_score(y, (oof.prob >= 0.5).astype(int), average="macro")
grid = {}
vids = {v: (g.z.to_numpy(), g.sec_idx.to_numpy()) for v, g in oof.groupby("video_id")}
vmeta = oof.groupby("video_id").agg(subject=("subject", "first"), angle=("angle", "first"), fold=("fold", "first"))
for k in KS:
    s = pd.Series({v: vid_score(z, p, k) for v, (z, p) in vids.items()})
    for t in TS:
        lab = (s >= t).astype(int)
        grid[(k, float(t))] = f1_score(y, oof.video_id.map(lab).to_numpy(), average="macro")
# smooth over neighbouring t for robustness
best_key, best_val = None, -1
for (k, t), v in grid.items():
    nb = [grid.get((k, round(t + d, 2)), v) for d in (-0.1, 0.0, 0.1)]
    sv = float(np.mean(nb))
    if sv > best_val:
        best_key, best_val = (k, t), sv
K, T = best_key
s_best = pd.Series({v: vid_score(z, p, K) for v, (z, p) in vids.items()})
vm = vmeta.join(s_best.rename("s"))
vm["r"] = vm.groupby(["subject", "angle"])["s"].rank(ascending=False, method="first")
grp_f1 = f1_score(y, oof.video_id.map((vm.r <= 4).astype(int)).to_numpy(), average="macro")
per_fold = {}
for f in sorted(oof.fold.unique()):
    m = (oof.fold == f).to_numpy()
    per_fold[int(f)] = round(f1_score(y[m], oof.video_id[m].map((s_best >= T).astype(int)).to_numpy(), average="macro"), 4)
print(f"[{NAME}] OOF window F1@0.5={win_f1:.4f} | video-agg best k={K} t={T:+.2f} F1={grid[best_key]:.4f} "
      f"(smoothed {best_val:.4f}) | per-fold={per_fold} | top4/group F1={grp_f1:.4f}", flush=True)

# ---------------- test chains ----------------
ch = pd.read_csv("artifacts/test_chains.csv")
# split implausibly long chains (two videos glued) at the weakest link, repeatedly
next_id = ch.chain_id.max() + 1
changed = True
while changed:
    changed = False
    for cid, g in ch.groupby("chain_id"):
        if len(g) >= 25:
            g = g.sort_values("pos")
            cut = g.iloc[5:-5].link_rmse.idxmax()
            cut_pos = ch.loc[cut, "pos"]
            idx = g.index[g.pos >= cut_pos]
            ch.loc[idx, "chain_id"] = next_id
            ch.loc[idx, "pos"] -= cut_pos
            next_id += 1
            changed = True
            break
ch["chain_len"] = ch.groupby("chain_id")["id"].transform("size")

sub = pd.read_csv(Path.home() / ".cache/kagglehub/competitions/data-slayer-4/sample_submission.csv")
te_p = np.load(TEP)
assert len(te_p) == len(sub)
zt = pd.Series(logit(te_p), index=sub["id"])
ch["z"] = ch.id.map(zt)
# fragments (short chains) have unknown absolute position -> use all windows
cs = {}
for cid, g in ch.groupby("chain_id"):
    pos = g.pos.to_numpy() if len(g) >= 12 else np.full(len(g), 99)
    cs[cid] = vid_score(g.z.to_numpy(), pos, K)
cs = pd.Series(cs)
ch["vlab"] = ch.chain_id.map((cs >= T).astype(int))

# subject+angle clusters on test chains
d = torch.load(FEAT, map_location="cpu", weights_only=False)
te = torch.nn.functional.normalize(d["test_cls"].float(), dim=2).mean(1).numpy()
rowof = {s: i for i, s in enumerate(d["test_ids"])}
cids = sorted(ch.chain_id.unique())
cemb = np.stack([te[ch[ch.chain_id == c].id.map(rowof).to_numpy()].mean(0) for c in cids])
cemb /= np.linalg.norm(cemb, axis=1, keepdims=True)
cl = pd.Series(fcluster(linkage(cemb, "average", metric="cosine"), t=12, criterion="maxclust"), index=cids)
glab = {}
for c in np.unique(cl):
    members = cl.index[cl == c]
    sc = cs.loc[members].sort_values(ascending=False)
    if len(members) == 8:
        for i, m in enumerate(sc.index):
            glab[m] = int(i < 4)
    else:  # irregular cluster -> fall back to threshold
        for m in members:
            glab[m] = int(cs[m] >= T)
ch["glab"] = ch.chain_id.map(pd.Series(glab))
# hybrid (action-onset labelling hypothesis): chain label from second 7 on, normal before;
# fragments (unknown position) keep the per-window prediction
HYB_START = 7
ch["wlab"] = (ch.z >= 0).astype(int)
ch["hyb"] = np.where(ch.chain_len >= 12, np.where(ch.pos >= HYB_START, ch.vlab, 0), ch.wlab)

Path("submissions").mkdir(exist_ok=True)
out = {}
for col, suffix in [("vlab", "vid"), ("glab", "vidgrp"), ("hyb", "hyb")]:
    lab = ch.set_index("id")[col]
    s = pd.DataFrame({"id": sub["id"], "label": sub["id"].map(lab).astype(int)})
    assert s.label.isin([0, 1]).all() and len(s) == len(sub)
    p = f"submissions/sub_{NAME}_{suffix}.csv"
    s.to_csv(p, index=False)
    out[suffix] = {"path": p, "counts": s.label.value_counts().to_dict()}
win_lab = (te_p >= 0.5).astype(int)
agree = {k: float((pd.read_csv(v["path"]).label.to_numpy() == win_lab).mean()) for k, v in out.items()}
vg = (pd.read_csv(out["vid"]["path"]).label == pd.read_csv(out["vidgrp"]["path"]).label).mean()
print(f"[{NAME}] test: chains={ch.chain_id.nunique()} cluster sizes={sorted(cl.value_counts().tolist())} | "
      f"vid counts={out['vid']['counts']} vidgrp counts={out['vidgrp']['counts']} | agree w/ window={agree} | vid~vidgrp={vg:.3f}",
      flush=True)
rep = {"name": NAME, "oof": OOF, "test_probs": TEP, "oof_window_f1": win_f1, "k": K, "t": T,
       "oof_video_f1": grid[best_key], "oof_video_f1_smoothed": best_val, "per_fold": per_fold, "oof_top4_group_f1": grp_f1,
       "outputs": out}
Path(f"artifacts/results/post_{NAME}.json").write_text(json.dumps(rep, indent=2, default=str))
