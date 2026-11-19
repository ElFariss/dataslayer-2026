"""Round-based ensemble of LoRA members + hierarchical temporal (seq2) models, with hybrid and group decoding.

Members: exp1, exp2b (5-fold H+ LoRA), dino7b / vjg / vjgr (3-fold LoRA), and seq2 groups = seed-averaged runs from
seq2_results/<run>/{oof,test_probs}.csv (pulled from the L40 box). Logits are averaged with equal weights.
OOF decodes: hybrid (video score = mean logit over sec>=7, threshold 0, label sec>=7) and group (top-4 of 8 videos per true
subject+angle group). Test: same, with the validated chain clustering (artifacts/test_clusters_full.csv; exact-8 clusters
only, threshold elsewhere; fragments per-window).
Usage: 27_ensemble2.py [CANDIDATE_TO_WRITE] [TAG]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent.parent
w = pd.read_csv(P / "campaign_data/windows.csv")
y = w.target_h2.to_numpy()
te_ids = pd.read_csv(P / "stage_l40/test_ids.csv").iloc[:, 0].to_numpy()
lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))


def macro_f1(t, p):
    out = []
    for c in (0, 1):
        tp = ((p == c) & (t == c)).sum(); fp = ((p == c) & (t != c)).sum(); fn = ((p != c) & (t == c)).sum()
        out.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(out))


M = {"exp1": (w.z_exp1.to_numpy(), lg(np.load(P / "stage_l40/exp1_dinov3_lora_test_probs.npy"))),
     "exp2b": (w.z_exp2b.to_numpy(), lg(np.load(P / "stage_l40/exp2b_dinov3_lora_temporal_test_probs.npy")))}
for k, tag in {"dino7b": "dino7b_lora3", "vjg": "vjg_lora3", "vjgr": "vjg_lora3_rect_s22"}.items():
    o = pd.read_csv(P / "colab_results" / tag / "oof.csv").set_index("clip_id").loc[w.clip_id, "prob"].to_numpy()
    t = pd.read_csv(P / "colab_results" / tag / "test_probs.csv").set_index("id").loc[te_ids, "prob"].to_numpy()
    M[k] = (lg(o), lg(t))
for d in sorted((P / "colab_results").glob("*/oof.csv")):
    tag = d.parent.name
    if tag in ("dino7b_lora3", "vjg_lora3", "vjg_lora3_rect_s22") or not (d.parent / "test_probs.csv").exists():
        continue
    o = pd.read_csv(d).set_index("clip_id").loc[w.clip_id, "prob"].to_numpy()
    t = pd.read_csv(d.parent / "test_probs.csv").set_index("id").loc[te_ids, "prob"].to_numpy()
    M["lora:" + tag] = (lg(o), lg(t))
S2 = P / "seq2_results"
groups = {}
for d in sorted(S2.glob("*/result.json")):
    n = d.parent.name
    base = n.rsplit("_s", 1)[0]
    o = pd.read_csv(d.parent / "oof.csv").set_index("clip_id").loc[w.clip_id, "prob"].to_numpy()
    t = pd.read_csv(d.parent / "test_probs.csv").set_index("id").loc[te_ids, "prob"].to_numpy()
    groups.setdefault(base, []).append((lg(o), lg(t)))
for base, runs in groups.items():
    M["s2:" + base] = (np.mean([r[0] for r in runs], 0), np.mean([r[1] for r in runs], 0))

vid = w.video_id.to_numpy(); sec = w.sec_idx.to_numpy()
vmeta = w.groupby("video_id").agg(subject=("subject", "first"), angle=("angle", "first"))


def oof_decodes(z):
    vs = pd.Series(z[sec >= 7]).groupby(vid[sec >= 7]).mean()
    hyb = ((pd.Series(vid).map(vs >= 0).to_numpy()) & (sec >= 7)).astype(int)
    r = vmeta.join(vs.rename("s")).groupby(["subject", "angle"]).s.rank(ascending=False, method="first")
    grp = ((pd.Series(vid).map(r <= 4).to_numpy()) & (sec >= 7)).astype(int)
    return macro_f1(y, hyb), macro_f1(y, grp), {f: round(macro_f1(y[w.fold == f], grp[w.fold == f]), 3) for f in range(5)}


print("members (OOF F1 hybrid@0 / group-top4):")
for k, (o, _) in sorted(M.items(), key=lambda kv: -oof_decodes(kv[1][0])[1]):
    h, g, _ = oof_decodes(o)
    print(f"  {k:34s} {h:.4f} / {g:.4f}  ({len(groups.get(k[3:], [1]))} run(s))")

s2 = sorted([k for k in M if k.startswith("s2:")], key=lambda k: -oof_decodes(M[k][0])[0])
best_s2 = s2[0]
CANDS = {"best_s2": [best_s2], "top2_s2": s2[:2], "top3_s2": s2[:3],
         "best_s2+lora3": [best_s2, "vjg", "vjgr", "dino7b"], "top2_s2+lora3": s2[:2] + ["vjg", "vjgr", "dino7b"],
         "top2_s2+all_lora": s2[:2] + ["vjg", "vjgr", "dino7b", "exp1", "exp2b"]}
FAMS = ["s2:vjepa+mp_tf_e60", "s2:vjepa+mp_transformer", "s2:bl_vjepa+mp_tf", "s2:rk1_vjepa+mp_tf"]  # fixed a priori (round 7)
LORAS = ["vjg", "vjgr", "dino7b", "exp1", "exp2b"] + [k for k in M if k.startswith("lora:")]
if all(f in M for f in FAMS):
    CANDS["broad"] = FAMS + LORAS
    if "s2:w360_vjepa+mp+pose_tf" in M:   # 19 Nov: 0.5 broad + 0.5 WiLoR 3D-hand temporal family (repeat = weight)
        CANDS["broad_wilor"] = CANDS["broad"] + ["s2:w360_vjepa+mp+pose_tf"] * len(CANDS["broad"])
print("candidates:")
res = {}
for name, ms in CANDS.items():
    z = np.mean([M[m][0] for m in ms], 0)
    h, g, pf = oof_decodes(z)
    res[name] = {"members": ms, "hybrid0": h, "group": g, "group_per_fold": pf}
    print(f"  {name:20s} hybrid@0 {h:.4f}  group {g:.4f}  folds {pf}  {ms}")

if len(sys.argv) > 1:
    name, tag = sys.argv[1], sys.argv[2]
    ms = res[name]["members"]
    zt = pd.Series(np.mean([M[m][1] for m in ms], 0), index=te_ids)
    ch = pd.read_csv(P / "artifacts/test_clusters_full.csv")
    ch["z"] = ch.id.map(zt)
    score = {c: (g.z[g.pos >= 7].mean() if (g.pos >= 7).sum() >= 4 else g.z.mean()) for c, g in ch.groupby("chain_id")}
    score = pd.Series(score)
    cinfo = ch.groupby("chain_id").agg(cluster=("cluster", "first"), size=("cluster_size", "first"), L=("chain_len", "first"))
    vl = (score >= 0).astype(int)
    for c, gg in cinfo[(cinfo["size"] == 8) & (cinfo.cluster >= 0)].groupby("cluster"):
        top = score.loc[gg.index].sort_values(ascending=False).index[:4]
        vl.loc[gg.index] = 0
        vl.loc[top] = 1
    lab = {}
    for c, gg in ch.groupby("chain_id"):
        for i, p, zz in zip(gg.id, gg.pos, gg.z):
            lab[i] = int(vl[c] and p >= 7) if cinfo.L[c] >= 12 else int(zz >= 0)
    sub = pd.DataFrame({"id": te_ids, "label": pd.Series(te_ids).map(lab).astype(int)})
    assert len(sub) == 1515 and sub.label.isin([0, 1]).all() and sub.id.is_unique
    out = P / "submissions" / f"sub_{tag}_{name}.csv"
    sub.to_csv(out, index=False)
    b = pd.read_csv(P / "submissions/sub_final_B_group_full.csv").set_index("id").loc[te_ids, "label"].to_numpy()
    full = cinfo.L >= 12
    print(f"wrote {out.name}: positives {int(sub.label.sum())}, cheat full chains {int(vl[full].sum())}/{int(full.sum())}, "
          f"differs from B (LB 0.9866) on {int((b != sub.label.to_numpy()).sum())} windows; "
          f"threshold-only cheat chains {int((score[full] >= 0).sum())}")
    (P / "artifacts/results" / f"ens2_{tag}.json").write_text(json.dumps({"candidates": res, "written": name, "out": str(out)}, indent=1))
