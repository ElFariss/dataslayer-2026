"""Submission B: the six-model ensemble of scripts/22 (vthr 0) + design-aware group decoding.

Test chains are clustered into 12 subject+angle groups (DINOv3-base CLS chain means, cosine average linkage — the method
validated on train by simulation: purity 0.986, 11/12 exact groups, F1 0.9428 vs 0.9147 for the plain threshold).
In clusters of exactly 8 chains, the 4 highest-scoring chains are cheat (design: 4 cheat + 4 normal per group);
otherwise the threshold label is kept. Hybrid labelling (sec >= 7) for full chains; fragments keep per-window labels.
Usage: 23_group_decode.py [cluster_on=all|full]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import fcluster, linkage

MODE = sys.argv[1] if len(sys.argv) > 1 else "all"
P = Path(__file__).resolve().parent.parent
src = (P / "scripts/22_final_ensemble.py").read_text().split("# ------------------------------------------------------------------ OOF selection")[0]
g = {"__file__": str(P / "scripts/22_final_ensemble.py"), "__name__": "group"}
sys.argv = ["22"]
exec(compile(src, "ens", "exec"), g)
te, ch, SUB = g["te"], g["ch"], g["SUB"]
MEMBERS = ["exp1", "exp2b", "dino7b", "vjg", "vjgr", "seqv"]
z = pd.Series(np.mean([te[m] for m in MEMBERS], 0), index=SUB.id)
ch["z"] = ch.id.map(z)
full = ch.chain_len >= 12
score = {}
for c, gg in ch.groupby("chain_id"):
    m = gg.pos >= 7
    score[c] = gg.z[m].mean() if (len(gg) >= 12 and m.sum() >= 4) else gg.z.mean()
score = pd.Series(score)

d = torch.load(P / "artifacts/features/vit_base_patch16_dinov3_lvd1689m__256x448__step3.pt", map_location="cpu", weights_only=False)
emb = torch.nn.functional.normalize(d["test_cls"].float(), dim=2).mean(1).numpy()
row = {s: i for i, s in enumerate(d["test_ids"])}
cids = sorted(ch[full].chain_id.unique()) if MODE == "full" else sorted(ch.chain_id.unique())
ce = np.stack([emb[ch[ch.chain_id == c].id.map(row).to_numpy()].mean(0) for c in cids])
ce /= np.linalg.norm(ce, axis=1, keepdims=True)
cl = pd.Series(fcluster(linkage(ce, "average", metric="cosine"), t=12, criterion="maxclust"), index=cids)
sizes = cl.value_counts()
vlab = (score >= 0.0).astype(int)
n_changed = 0
for c in sizes.index[sizes == 8]:
    mem = cl.index[cl == c]
    top = score.loc[mem].sort_values(ascending=False).index[:4]
    new = pd.Series(0, index=mem)
    new.loc[top] = 1
    n_changed += int((new != vlab.loc[mem]).sum())
    vlab.loc[mem] = new
lab = {}
for c, gg in ch.groupby("chain_id"):
    for i, p, zz in zip(gg.id, gg.pos, gg.z):
        lab[i] = int(vlab[c] and p >= 7) if len(gg) >= 12 else int(zz >= 0)
sub = pd.DataFrame({"id": SUB.id, "label": SUB.id.map(lab).astype(int)})
assert len(sub) == len(SUB) and sub.label.isin([0, 1]).all()
out = P / "submissions" / f"sub_final_B_group_{MODE}.csv"
sub.to_csv(out, index=False)
a = pd.read_csv(P / "submissions/sub_final_A0_all6.csv").set_index("id").loc[SUB.id, "label"].to_numpy()
print(f"[{MODE}] cluster sizes {sorted(sizes.tolist())}; exact-8 clusters {int((sizes == 8).sum())}/12; chain labels changed {n_changed}; "
      f"cheat chains {int(vlab[ch[full].chain_id.unique()].sum())}/{full.groupby(ch.chain_id).first().sum()}; positives {int(sub.label.sum())}; "
      f"agreement with A {np.mean(a == sub.label.to_numpy()):.3f} -> {out.name}", flush=True)
