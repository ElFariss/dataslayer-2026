"""Video-level "action minus intro" model: each video's seconds >= 7 compared with its own seconds < 7.

Every video opens with ~7 s of ordinary behaviour, so per-video deltas remove person / camera-angle effects. Features
(MediaPipe, 10 frames per second) per video: robust pose-based head yaw/pitch proxies, face yaw/pitch/gaze, wrist-to-nose
distances and wrist heights (normalised by shoulder width), hand presence; for each signal the mean / std / p10 / p90 /
mean |frame diff| over the action period, the same over the intro, and their differences; plus head-turn oscillation
counts. Optionally the V-JEPA embedding shift (mean action − mean intro), PCA-reduced inside each training fold.
Model: LightGBM / logistic regression, 5-fold subject split (same folds as the other members). Outputs a video logit.
Writes video_delta/{oof_video.csv,test_chain.csv} and prints OOF video AUC and the effect on the best ensemble.
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

P = Path(__file__).resolve().parent.parent
OUT = P / "video_delta"
OUT.mkdir(exist_ok=True)
w = pd.read_csv(P / "campaign_data/windows.csv")
mtr = np.load(P / "mp_feats/mp_train.npz"); mte = np.load(P / "mp_feats/mp_test.npz")
assert (mtr["ids"] == w.clip_id.to_numpy()).all()
ch = pd.read_csv(P / "artifacts/test_clusters_full.csv")
te_ids = pd.read_csv(P / "stage_l40/test_ids.csv").iloc[:, 0].to_numpy()
mi = pd.Series(np.arange(len(mte["ids"])), index=mte["ids"])


def lmk(F, j):  # pose landmark j -> (x, y, vis)
    o = 20 + 4 * j
    return F[..., o], F[..., o + 1], F[..., o + 3]


def frame_signals(F):  # F: (frames, 104) -> dict of per-frame signals (nan when undetected)
    nx, ny, nv = lmk(F, 0)
    lex, ley, _ = lmk(F, 7); rex, rey, _ = lmk(F, 8)
    lsx, lsy, _ = lmk(F, 11); rsx, rsy, _ = lmk(F, 12)
    lwx, lwy, lwv = lmk(F, 15); rwx, rwy, rwv = lmk(F, 16)
    sw = np.abs(lsx - rsx) + 1e-3
    ok = nv > 0
    nan = lambda a, m: np.where(m, a, np.nan)
    s = {"yaw_p": nan((nx - (lex + rex) / 2) / (np.abs(lex - rex) + 1e-3), ok),
         "pitch_p": nan((ny - (lsy + rsy) / 2) / sw, ok),
         "nose_x": nan((nx - (lsx + rsx) / 2) / sw, ok),
         "lw_nose": nan(np.hypot(lwx - nx, lwy - ny) / sw, ok & (lwv > 0.3)),
         "rw_nose": nan(np.hypot(rwx - nx, rwy - ny) / sw, ok & (rwv > 0.3)),
         "lw_h": nan((lwy - (lsy + rsy) / 2) / sw, ok & (lwv > 0.3)),
         "rw_h": nan((rwy - (lsy + rsy) / 2) / sw, ok & (rwv > 0.3)),
         "hands": (F[..., 88] > 0).astype(float) + (F[..., 96] > 0).astype(float),
         "face": (F[..., 0] > 0).astype(float)}
    fm = F[..., 0] > 0
    for k, i in (("f_yaw", 1), ("f_pitch", 2), ("f_roll", 3), ("g_down", 7), ("g_in", 9), ("g_out", 11), ("g_up", 13)):
        s[k] = nan(F[..., i] if i < 7 else (F[..., i] + F[..., i + 1]) / 2, fm)
    return s


def stats(x):
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return [np.nan] * 5
    return [x.mean(), x.std(), np.percentile(x, 10), np.percentile(x, 90), np.abs(np.diff(x)).mean()]


def video_features(frames_pre, frames_post):
    a, b = frame_signals(frames_pre), frame_signals(frames_post)
    feat = {}
    for k in a:
        sa, sb = stats(a[k]), stats(b[k])
        for n, va, vb in zip(("mean", "std", "p10", "p90", "absdiff"), sa, sb):
            feat[f"{k}_{n}_post"] = vb
            feat[f"{k}_{n}_d"] = vb - va
    for k in ("yaw_p", "nose_x", "f_yaw"):
        for tag, s in (("post", b[k]), ("pre", a[k])):
            x = s[np.isfinite(s)]
            feat[f"{k}_osc_{tag}"] = (np.abs(np.diff(np.sign(x - np.median(x)))) > 0).mean() if len(x) > 5 else np.nan
        feat[f"{k}_osc_d"] = feat[f"{k}_osc_post"] - feat[f"{k}_osc_pre"]
    return feat


# ---- train videos
rows, meta = [], []
for v, g in w.groupby("video_id"):
    idx = g.index.to_numpy(); sec = g.sec_idx.to_numpy()
    Fv = mtr["feat"][idx]
    rows.append(video_features(Fv[sec < 7].reshape(-1, 104), Fv[sec >= 7].reshape(-1, 104)))
    meta.append({"video_id": v, "fold": g.fold.iloc[0], "label": g.label.iloc[0], "subject": g.subject.iloc[0],
                 "angle": g.angle.iloc[0], "behavior": g.behavior.iloc[0]})
Xv = pd.DataFrame(rows); mv = pd.DataFrame(meta)
# ---- test full chains
trows, tmeta = [], []
for c, g in ch[ch.chain_len >= 12].groupby("chain_id"):
    g = g.sort_values("pos")
    Fv = mte["feat"][mi.loc[g.id].to_numpy()]
    pos = g.pos.to_numpy()
    trows.append(video_features(Fv[pos < 7].reshape(-1, 104), Fv[pos >= 7].reshape(-1, 104)))
    tmeta.append({"chain_id": c})
Xt = pd.DataFrame(trows)[Xv.columns]; mt = pd.DataFrame(tmeta)

# V-JEPA embedding shift (frozen sq384 per-window mean of tubelet means)
vj_tr = np.load(P / "stage_l40/train_sq384_tmean.npy").astype(np.float32).mean(1)
vj_te = np.load(P / "stage_l40/test_sq384_tmean.npy").astype(np.float32).mean(1)
ti = pd.Series(np.arange(len(te_ids)), index=te_ids)
dv_tr = np.stack([vj_tr[g.index[g.sec_idx >= 7]].mean(0) - vj_tr[g.index[g.sec_idx < 7]].mean(0) for _, g in w.groupby("video_id")])
dv_te = np.stack([vj_te[ti.loc[g[g.pos >= 7].id]].mean(0) - vj_te[ti.loc[g[g.pos < 7].id]].mean(0)
                  for _, g in ch[ch.chain_len >= 12].groupby("chain_id")])

y = mv.label.to_numpy()
oof = {k: np.zeros(len(mv)) for k in ("lgb_mp", "lr_mp", "lr_mp_vj")}
tst = {k: np.zeros(len(mt)) for k in oof}
for f in range(5):
    tr, va = (mv.fold != f).to_numpy(), (mv.fold == f).to_numpy()
    med = Xv[tr].median()
    A, B, Tt = Xv[tr].fillna(med).to_numpy(), Xv[va].fillna(med).to_numpy(), Xt.fillna(med).to_numpy()
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=10, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, verbose=-1, random_state=f)
    m.fit(A, y[tr])
    oof["lgb_mp"][va] = m.predict_proba(B)[:, 1]; tst["lgb_mp"] += m.predict_proba(Tt)[:, 1] / 5
    sc = StandardScaler().fit(A)
    lr = LogisticRegression(C=0.05, max_iter=3000).fit(sc.transform(A), y[tr])
    oof["lr_mp"][va] = lr.predict_proba(sc.transform(B))[:, 1]; tst["lr_mp"] += lr.predict_proba(sc.transform(Tt))[:, 1] / 5
    pca = PCA(32, random_state=0).fit(dv_tr[tr])
    A2, B2, T2 = (np.hstack([sc.transform(X), pca.transform(D) / 10]) for X, D in ((A, dv_tr[tr]), (B, dv_tr[va]), (Tt, dv_te)))
    sc2 = StandardScaler().fit(A2)
    lr2 = LogisticRegression(C=0.05, max_iter=3000).fit(sc2.transform(A2), y[tr])
    oof["lr_mp_vj"][va] = lr2.predict_proba(sc2.transform(B2))[:, 1]; tst["lr_mp_vj"] += lr2.predict_proba(sc2.transform(T2))[:, 1] / 5
for k in oof:
    pv = mv.assign(p=oof[k])
    sub = pv[pv.behavior.isin(["Repeated_Peeking", "Checking_Smartwatch"])]
    print(f"{k:9s} video AUC {roc_auc_score(y, oof[k]):.4f}   Peeking-vs-CheckingWatch AUC {roc_auc_score(sub.label, sub.p):.4f}")
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
pd.DataFrame({"video_id": mv.video_id, **{k: lg(v) for k, v in oof.items()}}).to_csv(OUT / "oof_video.csv", index=False)
pd.DataFrame({"chain_id": mt.chain_id, **{k: lg(v) for k, v in tst.items()}}).to_csv(OUT / "test_chain.csv", index=False)
print("wrote", OUT)
