"""Assemble vjepa_data/ for the sequence sweep and run a per-window linear probe (V-JEPA 2 ViT-g vs DINOv3 H+)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

P = Path(__file__).resolve().parent.parent
C, D = P / "campaign_data", P / "vjepa_data"
for f in ("windows.csv", "split_screen.json", "emb_hplus.npy"):
    shutil.copy(C / f, D / f)
w = pd.read_csv(D / "windows.csv")
ids = pd.read_csv(D / "train_ids.csv").iloc[:, 0]
assert (ids.to_numpy() == w.clip_id.to_numpy()).all(), "train embedding order differs from windows.csv"
embs = {"hplus": np.load(D / "emb_hplus.npy")}
for m in ("sq384", "rect"):
    e = np.load(D / f"train_{m}_mean.npy")
    assert e.shape[0] == len(w) and np.isfinite(e.astype(np.float32)).all()
    np.save(D / f"emb_vjg_{m}.npy", e)
    embs[f"vjg_{m}"] = e
np.save(D / "emb_hplus_vjg.npy", np.concatenate([embs["hplus"], embs["vjg_sq384"]], 1))
embs["hplus_vjg"] = np.load(D / "emb_hplus_vjg.npy")

# per-window linear probe, 5-fold subject CV; active windows = sec >= 6 (matches HANDOFF exp0 'Active' metrics)
act = w.sec_idx.to_numpy() >= 6
res = {}
for name, e in embs.items():
    X = e.astype(np.float32)
    oof = np.zeros(len(w))
    for f in range(5):
        tr, va = (w.fold != f).to_numpy(), (w.fold == f).to_numpy()
        sc = StandardScaler().fit(X[tr & act])
        clf = LogisticRegression(C=0.01, max_iter=2000).fit(sc.transform(X[tr & act]), w.label[tr & act])
        oof[va] = clf.predict_proba(sc.transform(X[va]))[:, 1]
    res[name] = {"active_auc_video_label": round(roc_auc_score(w.label[act], oof[act]), 4),
                 "auc_target_h2_all": round(roc_auc_score(w.target_h2, oof), 4), "dim": int(X.shape[1])}
    print(name, res[name], flush=True)
(D / "probe.json").write_text(json.dumps(res, indent=1))
