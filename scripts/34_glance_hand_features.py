"""Engineered behaviour features from 30 fps MediaPipe pose/hands + a within-group re-ranker on top of the C2 ensemble.

Hypotheses (user, 18 Nov):
  * Repeated_Peeking = the head returns to the SAME direction several times; Looking_Around = many directions, once each.
  * Using_Smartwatch = a finger of the other hand touches the watch wrist; Checking_Smartwatch = only a wrist lift + look.
Per sequence (train video / test chain), everything relative to the person's own intro (seconds < 7):
  head direction h(t) = nose − centre of visible ears/eyes, in pixels / body scale; median + moving-average smoothing;
  excursions on the action period (sec >= 7) with hysteresis (enter > 3, exit < 1.5 robust-sd units, >= 4 frames);
  revisit statistics: number of excursions, size of the largest same-direction cluster (cosine > 0.8), number of
  direction clusters, repeat ratio, durations, time away; hand contact: min fingertip-to-other-wrist distance (pose
  index/thumb/pinky; hand-model index tip to other wrist), contact fractions, longest contact run; wrist height / wrist-to-
  nose distance; look-down-with-raised-wrist fraction. Post-period stats and post − pre differences.
Re-ranker: LightGBM / logistic regression on [C2 ensemble video score + features], 5-fold subject split, then the same
top-4-per-group decode. Prints pair-wise AUCs, OOF group F1 vs C2, and which swaps are fixed or created.
Usage: 34_glance_hand_features.py [--write TAG]
"""
import argparse
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter, uniform_filter1d
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

P = Path(__file__).resolve().parent.parent
W_PX, H_PX = 640.0, 360.0
F_POSE = 132


def xy(P_, j):
    return P_[:, j, 0] * W_PX, P_[:, j, 1] * H_PX, P_[:, j, 3]


def interp(a, ok):
    a = a.astype(np.float64).copy()
    if ok.sum() < 3:
        return np.full_like(a, np.nan)
    idx = np.arange(len(a))
    a[~ok] = np.interp(idx[~ok], idx[ok], a[ok])
    return a


def smooth(a):
    return uniform_filter1d(median_filter(a, 5, mode="nearest"), 5, mode="nearest")


def runs(mask):
    """lengths of consecutive True runs"""
    out, c = [], 0
    for m in mask:
        if m:
            c += 1
        elif c:
            out.append(c); c = 0
    if c:
        out.append(c)
    return out


def seq_features(feat, sec):
    """feat: (T, 220) frames of one sequence; sec: (T,) second index of each frame."""
    T = len(feat)
    Pz = feat[:, :F_POSE].astype(np.float32).reshape(T, 33, 4)
    nx, ny, nv = xy(Pz, 0)
    ok_n = nv > 0.5
    pts = [xy(Pz, j) for j in (7, 8, 2, 5)]           # ears and eyes
    cx = np.nansum([np.where(v > 0.5, x, 0) for x, _, v in pts], 0) / np.maximum(1, sum((v > 0.5).astype(int) for _, _, v in pts))
    cy = np.nansum([np.where(v > 0.5, y, 0) for _, y, v in pts], 0) / np.maximum(1, sum((v > 0.5).astype(int) for _, _, v in pts))
    lsx, lsy, lsv = xy(Pz, 11); rsx, rsy, rsv = xy(Pz, 12)
    smx, smy = (lsx + rsx) / 2, (lsy + rsy) / 2
    ok_s = (lsv > 0.5) & (rsv > 0.5)
    scale_t = np.maximum(np.abs(lsx - rsx), np.hypot(nx - smx, ny - smy))
    scale = float(np.median(scale_t[ok_s & ok_n])) if (ok_s & ok_n).sum() > 10 else 100.0
    ok_h = ok_n & (sum((v > 0.5).astype(int) for _, _, v in pts) > 0)
    f = {}
    pre, post = sec < 7, sec >= 7
    if ok_h.sum() < 10:
        return f
    hx = smooth(interp((nx - cx) / scale, ok_h)); hy = smooth(interp((ny - cy) / scale, ok_h))
    ref = pre if (pre & ok_h).sum() > 20 else ok_h
    bx, by = np.median(hx[ref]), np.median(hy[ref])
    sx = max(1.4826 * np.median(np.abs(hx[ref] - bx)), 0.02); sy = max(1.4826 * np.median(np.abs(hy[ref] - by)), 0.02)
    dev = np.hypot((hx - bx) / sx, (hy - by) / sy)

    def excursions(mask_period):
        ex, inside, start = [], False, 0
        for t in np.where(mask_period)[0]:
            if not inside and dev[t] > 3:
                inside, start = True, t
            elif inside and dev[t] < 1.5:
                inside = False
                if t - start >= 4:
                    ex.append((start, t))
        if inside and np.where(mask_period)[0][-1] - start >= 4:
            ex.append((start, np.where(mask_period)[0][-1]))
        return ex

    for tag, m in (("post", post), ("pre", pre)):
        ex = excursions(m)
        secs = max(1.0, m.sum() / 30.0)
        f[f"exc_n_{tag}"] = len(ex) / secs * 10          # excursions per 10 s
        if ex:
            dirs = np.array([[np.mean(hx[a:b] - bx) / sx, np.mean(hy[a:b] - by) / sy] for a, b in ex])
            mag = np.linalg.norm(dirs, axis=1) + 1e-6
            u = dirs / mag[:, None]
            sim = (u @ u.T > 0.8) & (np.minimum(mag[:, None], mag[None]) / np.maximum(mag[:, None], mag[None]) > 0.5)
            comp, seen = [], set()
            for i in range(len(ex)):
                if i in seen:
                    continue
                stack, cc = [i], 0
                while stack:
                    k = stack.pop()
                    if k in seen:
                        continue
                    seen.add(k); cc += 1
                    stack += list(np.where(sim[k])[0])
                comp.append(cc)
            dur = np.array([b - a for a, b in ex]) / 30.0
            f[f"exc_maxsame_{tag}"] = max(comp)
            f[f"exc_nclusters_{tag}"] = len(comp)
            f[f"exc_repeat_{tag}"] = max(comp) / len(ex)
            f[f"exc_dur_mean_{tag}"] = dur.mean()
            f[f"exc_dur_max_{tag}"] = dur.max()
            f[f"exc_mag_mean_{tag}"] = mag.mean()
            f[f"exc_away_frac_{tag}"] = sum(b - a for a, b in ex) / m.sum()
            f[f"exc_dir_down_{tag}"] = float(np.mean(dirs[:, 1] > 0))
        else:
            for k in ("maxsame", "nclusters", "repeat", "dur_mean", "dur_max", "mag_mean", "away_frac", "dir_down"):
                f[f"exc_{k}_{tag}"] = 0.0
        f[f"dev_p90_{tag}"] = float(np.percentile(dev[m], 90)) if m.any() else np.nan
        f[f"dev_mean_{tag}"] = float(dev[m].mean()) if m.any() else np.nan
    # ---- hands: fingertip of one hand to the other wrist (pose), hand-model index tip to the other hand's wrist
    lwx, lwy, lwv = xy(Pz, 15); rwx, rwy, rwv = xy(Pz, 16)
    def fing(js, wx, wy, wv):
        ds = []
        for j in js:
            x, y, v = xy(Pz, j)
            ds.append(np.where((v > 0.5) & (wv > 0.5), np.hypot(x - wx, y - wy) / scale, np.nan))
        return np.nanmin(np.stack(ds), 0) if ds else None
    with np.errstate(all="ignore"):
        dl = fing((19, 21, 17), rwx, rwy, rwv)       # left-hand fingers -> right wrist
        dr = fing((20, 22, 18), lwx, lwy, lwv)       # right-hand fingers -> left wrist
        dpose = np.nanmin(np.stack([dl, dr]), 0)
        hp = feat[:, F_POSE:].astype(np.float32).reshape(T, 2, 44)
        both = (hp[:, 0, 0] > 0) & (hp[:, 1, 0] > 0)
        def hxy(k, i):
            return hp[:, k, 2 + 2 * i] * W_PX, hp[:, k, 3 + 2 * i] * H_PX
        d01 = np.hypot(hxy(0, 8)[0] - hxy(1, 0)[0], hxy(0, 8)[1] - hxy(1, 0)[1])
        d10 = np.hypot(hxy(1, 8)[0] - hxy(0, 0)[0], hxy(1, 8)[1] - hxy(0, 0)[1])
        dhand = np.where(both, np.minimum(d01, d10) / scale, np.nan)
        wh = np.nanmin(np.stack([np.where(lwv > 0.5, (lwy - smy) / scale, np.nan), np.where(rwv > 0.5, (rwy - smy) / scale, np.nan)]), 0)
        wn = np.nanmin(np.stack([np.where((lwv > 0.5) & ok_n, np.hypot(lwx - nx, lwy - ny) / scale, np.nan),
                                 np.where((rwv > 0.5) & ok_n, np.hypot(rwx - nx, rwy - ny) / scale, np.nan)]), 0)
        down = (hy - by) / sy > 2
        for tag, m in (("post", post), ("pre", pre)):
            for nm, d in (("cpose", dpose), ("chand", dhand)):
                x = d[m]; x = x[np.isfinite(x)]
                f[f"{nm}_p10_{tag}"] = np.percentile(x, 10) if len(x) > 5 else np.nan
                f[f"{nm}_frac035_{tag}"] = (x < 0.35).mean() if len(x) > 5 else np.nan
                f[f"{nm}_frac060_{tag}"] = (x < 0.60).mean() if len(x) > 5 else np.nan
                cm = np.isfinite(d) & (d < 0.45) & m
                f[f"{nm}_longrun_{tag}"] = max(runs(cm), default=0) / 30.0
            f[f"both_hands_frac_{tag}"] = both[m].mean() if m.any() else np.nan
            x = wh[m]; x = x[np.isfinite(x)]
            f[f"wrist_h_p10_{tag}"] = np.percentile(x, 10) if len(x) > 5 else np.nan
            f[f"wrist_raised_frac_{tag}"] = (x < 0.3).mean() if len(x) > 5 else np.nan
            x = wn[m]; x = x[np.isfinite(x)]
            f[f"wrist_nose_p10_{tag}"] = np.percentile(x, 10) if len(x) > 5 else np.nan
            f[f"down_wristup_frac_{tag}"] = float(np.mean(down[m] & (np.nan_to_num(wh[m], nan=9) < 0.5))) if m.any() else np.nan
    for k in list(f):
        if k.endswith("_post") and k[:-5] + "_pre" in f:
            f[k[:-5] + "_d"] = f[k] - f[k[:-5] + "_pre"]
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write")
    a = ap.parse_args()
    w = pd.read_csv(P / "campaign_data/windows.csv")
    tr = np.load(P / "mp30/mp30_train.npz"); te = np.load(P / "mp30/mp30_test.npz")
    ti = pd.Series(np.arange(len(tr["ids"])), index=tr["ids"])
    rows, vids = [], []
    for v, g in w.sort_values(["video_id", "sec_idx"]).groupby("video_id"):
        fr = tr["feat"][ti.loc[g.clip_id].to_numpy()].reshape(-1, 220)
        sec = np.repeat(g.sec_idx.to_numpy(), 30)
        rows.append(seq_features(fr, sec)); vids.append(v)
    X = pd.DataFrame(rows, index=vids)
    ch = pd.read_csv(P / "artifacts/test_clusters_full.csv")
    tei = pd.Series(np.arange(len(te["ids"])), index=te["ids"])
    trow, cids = [], []
    for c, g in ch[ch.chain_len >= 12].sort_values(["chain_id", "pos"]).groupby("chain_id"):
        fr = te["feat"][tei.loc[g.id].to_numpy()].reshape(-1, 220)
        trow.append(seq_features(fr, np.repeat(g.pos.to_numpy(), 30))); cids.append(c)
    Xt = pd.DataFrame(trow, index=cids).reindex(columns=X.columns)
    print("features", X.shape[1], "| train videos", len(X), "| test chains", len(Xt))

    # C2 ensemble video scores (OOF and test)
    sys.argv = ["27"]
    src = (P / "scripts/27_ensemble2.py").read_text().split('print("members')[0]
    gg = {"__file__": str(P / "scripts/27_ensemble2.py"), "__name__": "f34"}; exec(compile(src, "e", "exec"), gg)
    M = gg["M"]
    ms = ["s2:vjepa+mp_tf_e60", "s2:vjepa+mp_transformer", "s2:bl_vjepa+mp_tf", "s2:rk1_vjepa+mp_tf",
          "vjg", "vjgr", "dino7b", "exp1", "exp2b", "lora:vjg_lora3_sq_k12_s33"]
    z = np.mean([M[m][0] for m in ms], 0); zt = pd.Series(np.mean([M[m][1] for m in ms], 0), index=gg["te_ids"])
    sec, vid = w.sec_idx.to_numpy(), w.video_id.to_numpy()
    vs = pd.Series(z[sec >= 7]).groupby(vid[sec >= 7]).mean()
    meta = w.groupby("video_id").agg(label=("label", "first"), beh=("behavior", "first"), subject=("subject", "first"),
                                     angle=("angle", "first"), fold=("fold", "first")).loc[X.index]
    meta["ens"] = vs.loc[X.index]
    ch["z"] = ch.id.map(zt)
    tens = pd.Series({c: g.z[g.pos >= 7].mean() for c, g in ch[ch.chain_len >= 12].groupby("chain_id")}).loc[Xt.index]

    # pairwise separability of the hypothesis features
    pairs = {"Peeking(1) vs Looking_Around(0)": ("Repeated_Peeking", "Looking_Around"),
             "Using_SW(1) vs Checking_SW(0)": ("Using_Smartwatch", "Checking_Smartwatch"),
             "Peeking(1) vs Checking_SW(0)": ("Repeated_Peeking", "Checking_Smartwatch")}
    keyf = ["ens", "exc_n_post", "exc_maxsame_post", "exc_nclusters_post", "exc_repeat_post", "exc_maxsame_d", "exc_n_d",
            "cpose_p10_post", "cpose_frac035_post", "cpose_longrun_post", "chand_p10_post", "chand_frac035_post",
            "cpose_p10_d", "wrist_raised_frac_post", "down_wristup_frac_post"]
    D = X.join(meta)
    print("\npair-wise AUC (orientation-free: max(AUC, 1-AUC); n per class 52):")
    tab = {}
    for name, (pos, neg) in pairs.items():
        sub = D[D.beh.isin([pos, neg])]
        yy = (sub.beh == pos).astype(int)
        tab[name] = {k: (lambda s: max(s, 1 - s))(roc_auc_score(yy, sub[k].fillna(sub[k].median()))) for k in keyf if k in sub}
    print(pd.DataFrame(tab).round(3).to_string())

    # re-ranker
    y = meta.label.to_numpy()
    feats = list(X.columns)
    oof = {"lgb": np.zeros(len(X)), "lr": np.zeros(len(X))}
    tst = {"lgb": np.zeros(len(Xt)), "lr": np.zeros(len(Xt))}
    XA = X.copy(); XA["ens"] = meta.ens.to_numpy()
    XT = Xt.copy(); XT["ens"] = tens.to_numpy()
    for f in range(5):
        trm, vam = (meta.fold != f).to_numpy(), (meta.fold == f).to_numpy()
        med = XA[trm].median()
        A, B, C = XA[trm].fillna(med), XA[vam].fillna(med), XT.fillna(med)
        m = lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=5, min_child_samples=8, subsample=0.8,
                               subsample_freq=1, colsample_bytree=0.6, reg_lambda=2.0, verbose=-1, random_state=f)
        m.fit(A, y[trm])
        oof["lgb"][vam] = m.predict_proba(B)[:, 1]; tst["lgb"] += m.predict_proba(C)[:, 1] / 5
        sc = StandardScaler().fit(A)
        lr = LogisticRegression(C=0.1, max_iter=5000).fit(sc.transform(A), y[trm])
        oof["lr"][vam] = lr.predict_proba(sc.transform(B))[:, 1]; tst["lr"] += lr.predict_proba(sc.transform(C))[:, 1] / 5
    lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    def group_eval(score):
        r = meta.assign(s=score).groupby(["subject", "angle"]).s.rank(ascending=False, method="first")
        pv = (r <= 4).astype(int)
        lab = ((pd.Series(vid).map(pv).fillna(0).to_numpy() == 1) & (sec >= 7)).astype(int)
        return gg["macro_f1"](w.target_h2.to_numpy(), lab), pv
    base_f1, base_pv = group_eval(meta.ens.to_numpy())
    print(f"\nC2 ensemble alone: group F1 {base_f1:.4f}, wrong videos {int((base_pv != meta.label).sum())}")
    best = None
    for nm, o in oof.items():
        for alpha in (0.5, 1.0, 2.0):
            sc_ = meta.ens.to_numpy() / meta.ens.std() + alpha * lg(o) / lg(o).std()
            f1, pv = group_eval(sc_)
            fixed = int(((base_pv != meta.label) & (pv == meta.label)).sum()); broke = int(((base_pv == meta.label) & (pv != meta.label)).sum())
            print(f"  ens + {alpha}·{nm}: group F1 {f1:.4f}  wrong {int((pv != meta.label).sum())}  fixed {fixed} / broke {broke}")
            if best is None or f1 > best[0]:
                best = (f1, nm, alpha, pv)
    print("\nbest:", best[1], best[2], round(best[0], 4))
    pv = best[3]
    chg = meta[(pv != base_pv)][["subject", "angle", "beh", "label"]].assign(new_pred=pv[pv != base_pv], ens=meta.ens[pv != base_pv].round(2))
    print("videos whose label changed:\n", chg.sort_values(["subject", "angle"]).to_string())
    out = P / "glance_hand"; out.mkdir(exist_ok=True)
    X.join(meta).to_csv(out / "train_video_features.csv"); Xt.assign(ens=tens).to_csv(out / "test_chain_features.csv")
    pd.DataFrame({"video_id": X.index, "ens": meta.ens, **{k: lg(v) for k, v in oof.items()}}).to_csv(out / "oof_rerank.csv", index=False)
    pd.DataFrame({"chain_id": Xt.index, "ens": tens.to_numpy(), **{k: lg(v) for k, v in tst.items()}}).to_csv(out / "test_rerank.csv", index=False)
    if a.write:  # group decode on test with the re-ranked chain scores (exact-8 clusters), threshold elsewhere (C2 rule)
        nm, alpha = best[1], best[2]
        sct = tens / meta.ens.std() + alpha * lg(tst[nm]) / lg(oof[nm]).std()
        cinfo = ch.groupby("chain_id").agg(cluster=("cluster", "first"), size=("cluster_size", "first"), L=("chain_len", "first"))
        vl = (pd.Series({c: g.z[g.pos >= 7].mean() if (g.pos >= 7).sum() >= 4 else g.z.mean() for c, g in ch.groupby("chain_id")}) >= 0).astype(int)
        for c, g8 in cinfo[(cinfo["size"] == 8) & (cinfo.cluster >= 0)].groupby("cluster"):
            top = sct.loc[g8.index].sort_values(ascending=False).index[:4]
            vl.loc[g8.index] = 0; vl.loc[top] = 1
        lab = {}
        for c, g in ch.groupby("chain_id"):
            for i, p, zz in zip(g.id, g.pos, g.z):
                lab[i] = int(vl[c] and p >= 7) if cinfo.L[c] >= 12 else int(zz >= 0)
        te_ids = gg["te_ids"]
        sub = pd.DataFrame({"id": te_ids, "label": pd.Series(te_ids).map(lab).astype(int)})
        assert len(sub) == 1515 and sub.label.isin([0, 1]).all() and sub.id.is_unique
        c2 = pd.read_csv(P / "submissions/sub_C2_broad.csv").set_index("id").loc[te_ids, "label"].to_numpy()
        p = P / "submissions" / f"sub_{a.write}_rerank.csv"; sub.to_csv(p, index=False)
        print(f"wrote {p.name}: positives {int(sub.label.sum())}, differs from C2 on {int((sub.label.to_numpy() != c2).sum())} windows")


if __name__ == "__main__":
    main()
