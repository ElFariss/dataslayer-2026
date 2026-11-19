"""Final ensemble: equal-weight mean of member logits, hybrid decode (video score over sec>=7, label sec>=7), test chains.

Members (OOF on the 6456 dev windows + test probs in sample_submission order):
  exp1, exp2b        H+ LoRA (5-fold)                         artifacts/results/*_oof.csv / *_test_probs.npy
  dino7b, vjg, vjgr  ViT-7B / V-JEPA g / V-JEPA g native LoRA (3-fold)  colab_results/<tag>/{oof,test_probs}.csv
  seqv               seq transformer on frozen V-JEPA + lora_mean logits (5-fold)  vjepa_runs/<SEQ_RUN>/ (test inference here)
Selection uses OOF only: a small fixed candidate list of member sets, vthr chosen by a smoothed plateau on the grid.
Writes submissions/sub_final_<name>.csv for the chosen candidate and artifacts/results/final_ensemble.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

P = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P / "campaign_prep/source"))
from ds4.common import decode, macro_f1  # noqa: E402
from ds4.seq import T_MAX, SeqNet  # noqa: E402

SEQ_RUN = sys.argv[1] if len(sys.argv) > 1 else "vjg_sq384__lora_mean__transformer__h128__s22"
TAG = sys.argv[2] if len(sys.argv) > 2 else "A"
R = P / "artifacts/results"
SUB = pd.read_csv(Path.home() / ".cache/kagglehub/competitions/data-slayer-4/sample_submission.csv")
w = pd.read_csv(P / "campaign_data/windows.csv")
y = w.target_h2.to_numpy()


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def sig(z):
    return 1 / (1 + np.exp(-z))


# ------------------------------------------------------------------ test chains (same splitting as scripts/08)
ch = pd.read_csv(P / "artifacts/test_chains.csv")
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
ch["chain_len"] = ch.groupby("chain_id")["id"].transform("size")
assert set(ch.id) == set(SUB.id) and ch.id.is_unique

# ------------------------------------------------------------------ members
oof, te = {}, {}
for k, f in {"exp1": "exp1_dinov3_lora", "exp2b": "exp2b_dinov3_lora_temporal"}.items():
    oof[k] = w[f"z_{k}"].to_numpy()
    tp = np.load(R / f"{f}_test_probs.npy")
    assert len(tp) == len(SUB)
    te[k] = logit(tp)
for k, tag in {"dino7b": "dino7b_lora3", "vjg": "vjg_lora3", "vjgr": "vjg_lora3_rect_s22"}.items():
    o = pd.read_csv(P / "colab_results" / tag / "oof.csv").set_index("clip_id")
    oof[k] = logit(o.loc[w.clip_id, "prob"].to_numpy())
    t = pd.read_csv(P / "colab_results" / tag / "test_probs.csv").set_index("id")
    te[k] = logit(t.loc[SUB.id, "prob"].to_numpy())

# seq model: rebuild inputs exactly as ds4.seq.build_inputs (emb, logits, [motion], pos) and apply the 5 fold models
run = P / "vjepa_runs" / SEQ_RUN
params = json.loads((run / "result.json").read_text())["params"]
assert params["emb"] == "vjg_sq384" and params["logits"] == "lora_mean" and not params["motion"] and params["pos"] == "onehot"
models = torch.load(run / "seq_models.pt", map_location="cpu", weights_only=False)
emb_tr = np.load(P / "vjepa_data/emb_vjg_sq384.npy").astype(np.float32)
emb_te_raw = np.load(P / "vjepa_data/test_sq384_mean.npy").astype(np.float32)
te_ids = pd.read_csv(P / "vjepa_data/test_ids.csv").iloc[:, 0].to_numpy()
assert (te_ids == SUB.id.to_numpy()).all()
zl_tr = np.clip(w[["z_exp1", "z_exp2b"]].to_numpy(np.float32), -8, 8) / 4.0
zl_te = np.clip(np.stack([te["exp1"], te["exp2b"]], 1).astype(np.float32), -8, 8) / 4.0
pos_te = pd.Series(ch.set_index("id").pos).loc[SUB.id].to_numpy()
oh = lambda s: np.eye(T_MAX, dtype=np.float32)[np.minimum(s, T_MAX - 1)]
seq_oof_check = np.zeros(len(w))
te_seq = np.zeros(len(SUB))
rows_of = {c: np.array([np.where(SUB.id.to_numpy() == i)[0][0] for i in g.sort_values("pos").id]) for c, g in ch.groupby("chain_id")}
vids = {v: np.where(w.video_id.to_numpy() == v)[0] for v in w.video_id.unique()}
for f in range(5):
    tr = (w.fold != f).to_numpy()
    mu, sd = emb_tr[tr].mean(0), emb_tr[tr].std(0) + 1e-4
    Xtr = np.concatenate([(emb_tr - mu) / sd, zl_tr, oh(w.sec_idx.to_numpy())], 1).astype(np.float32)
    Xte = np.concatenate([(emb_te_raw - mu) / sd, zl_te, oh(pos_te)], 1).astype(np.float32)
    net = SeqNet(Xtr.shape[1], params)
    net.load_state_dict(models[f])
    net.eval()
    with torch.no_grad():
        for v, r in vids.items():
            if w.fold.to_numpy()[r[0]] == f:
                st, _, _ = net(torch.from_numpy(Xtr[r][None]), torch.ones(1, len(r), dtype=torch.bool))
                seq_oof_check[r] = torch.sigmoid(st)[0].numpy()
        for c, r in rows_of.items():
            st, _, _ = net(torch.from_numpy(Xte[r][None]), torch.ones(1, len(r), dtype=torch.bool))
            te_seq[r] += torch.sigmoid(st)[0].numpy() / 5
saved = pd.read_csv(run / "oof.csv").set_index("clip_id").loc[w.clip_id, "prob"].to_numpy()
dev = float(np.abs(saved - seq_oof_check).max())
print(f"seq OOF reproduction max |diff| = {dev:.2e}", flush=True)
assert dev < 1e-4, "seq model reapplication does not reproduce saved OOF"
oof["seqv"] = logit(saved)
te["seqv"] = logit(te_seq)

# ------------------------------------------------------------------ OOF selection
RULE = {"decode": "hybrid", "agg_start": 7, "onset": 7}
GRID = np.round(np.arange(-1.0, 1.01, 0.1), 2)
CANDS = {"all6": ["exp1", "exp2b", "dino7b", "vjg", "vjgr", "seqv"],
         "all6_no_exp1": ["exp2b", "dino7b", "vjg", "vjgr", "seqv"],
         "all6_no_dino7b": ["exp1", "exp2b", "vjg", "vjgr", "seqv"],
         "vjepa_only": ["vjg", "vjgr", "seqv"],
         "lora_only5": ["exp1", "exp2b", "dino7b", "vjg", "vjgr"]}
res = {}
for name, ms in CANDS.items():
    z = np.mean([oof[m] for m in ms], 0)
    f = np.array([macro_f1(y, decode(w, sig(z), {**RULE, "vthr": t})) for t in GRID])
    sm = np.convolve(np.pad(f, 1, mode="edge"), np.ones(3) / 3, mode="valid")  # smoothed over neighbouring thresholds
    i = int(np.argmax(sm))
    per_fold5 = {int(k): round(macro_f1(y[w.fold == k], decode(w, sig(z), {**RULE, "vthr": GRID[i]})[w.fold == k]), 4) for k in range(5)}
    res[name] = {"members": ms, "f1_at_0": float(f[GRID == 0][0]), "vthr": float(GRID[i]), "f1_at_vthr": float(f[i]),
                 "f1_smoothed": float(sm[i]), "per_fold5": per_fold5}
    print(f"{name:16s} F1@0 {res[name]['f1_at_0']:.4f}  vthr {GRID[i]:+.1f} F1 {f[i]:.4f} (smoothed {sm[i]:.4f})  folds {per_fold5}", flush=True)
for m in oof:
    print(f"  single {m:7s} F1@0 {macro_f1(y, decode(w, sig(oof[m]), {**RULE, 'vthr': 0.0})):.4f}", flush=True)

import os
best = os.environ.get("FIX_CAND") or max(res, key=lambda k: res[k]["f1_smoothed"])
if os.environ.get("FIX_VTHR") is not None:  # threshold fixed a priori (test score distribution is shifted vs OOF)
    res[best]["vthr"] = float(os.environ["FIX_VTHR"])
print("chosen:", best, res[best], flush=True)

# ------------------------------------------------------------------ test decode
z_te = pd.Series(np.mean([te[m] for m in res[best]["members"]], 0), index=SUB.id)
vthr = res[best]["vthr"]
ch["z"] = ch.id.map(z_te)
lab = {}
for c, g in ch.groupby("chain_id"):
    if len(g) >= 12:
        m = g.pos >= RULE["agg_start"]
        score = g.z[m].mean() if m.sum() >= 4 else g.z.mean()
        for i, p in zip(g.id, g.pos):
            lab[i] = int(score >= vthr and p >= RULE["onset"])
    else:  # fragment with unknown absolute position: per-window decision
        for i, zz in zip(g.id, g.z):
            lab[i] = int(zz >= 0)
sub = pd.DataFrame({"id": SUB.id, "label": SUB.id.map(lab).astype(int)})
assert len(sub) == len(SUB) and sub.label.isin([0, 1]).all() and list(sub.columns) == list(SUB.columns)
out = P / "submissions" / f"sub_final_{TAG}_{best}.csv"
sub.to_csv(out, index=False)
oof_rate = float(decode(w, sig(np.mean([oof[m] for m in res[best]['members']], 0)), {**RULE, "vthr": vthr}).mean())
frag = int((ch.chain_len < 12).sum())
print(f"wrote {out} positives {int(sub.label.sum())}/{len(sub)} = {sub.label.mean():.3f} (OOF pred rate {oof_rate:.3f}, "
      f"true OOF rate {y.mean():.3f}); chains {ch.chain_id.nunique()}, fragment windows {frag}", flush=True)
prev = pd.read_csv(P / "submissions/sub_exp1_hyb.csv").set_index("id").loc[SUB.id, "label"].to_numpy()
print(f"agreement with LB-0.8552 sub_exp1_hyb: {(prev == sub.label.to_numpy()).mean():.3f}", flush=True)
(R / f"final_ensemble_{TAG}.json").write_text(json.dumps({"seq_run": SEQ_RUN, "candidates": res, "chosen": best, "output": str(out),
                                                         "test_pos_rate": float(sub.label.mean()), "oof_pred_rate": oof_rate}, indent=1))
