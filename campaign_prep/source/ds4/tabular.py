"""Families `rule` (decode existing OOF logits) and `stack` (per-window learned stacker)."""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from .common import decode, sigmoid, write_oof

SOURCE_SETS = {
    "exp1": ["exp1"], "exp2b": ["exp2b"], "exp2ares": ["exp2ares"],
    "lora_mean": ["exp1", "exp2b"], "all_mean": ["exp0", "exp2a", "exp2ares", "exp1", "exp2b"],
}


def rule_rule(params: dict) -> dict:
    r = {"decode": params["decode"]}
    if params["decode"] == "window":
        r["wthr"] = params["wthr"]
    if params["decode"] == "hybrid":
        r.update(agg_start=params["agg_start"], vthr=params["vthr"], onset=params["onset"])
    return r


def run_rule(ctx, w: pd.DataFrame) -> dict:
    cols = [f"z_{s}" for s in SOURCE_SETS[ctx.params["source"]]]
    prob = sigmoid(w[cols].to_numpy().mean(1))
    rule = rule_rule(ctx.params)
    pred = decode(w, prob, rule)
    ctx.save_json("rule_model.json", {"family": "rule", "source_columns": cols, "combine": "mean_logit", "decode": rule})
    ctx.model("rule_model.json")
    write_oof(ctx, w, prob, pred, rule, {"oof_feature_caveat": "inputs are earlier models' OOF logits"})
    return {"validation": ["oof.csv", "decode.json"], "folds": 5}


def stack_features(w: pd.DataFrame, srcs: list[str], use_motion: bool, use_video: bool) -> pd.DataFrame:
    """Row-wise features; video aggregates use only the same video's own windows (no label use, no fitting)."""
    f = pd.DataFrame(index=w.index)
    f["sec"] = w.sec_idx
    f["rel_pos"] = w.sec_idx / w.n_secs
    f["after7"] = (w.sec_idx >= 7).astype(int)
    for s in srcs:
        z = w[f"z_{s}"]
        f[f"z_{s}"] = z
        if use_video:
            act = w.assign(z=z)[w.sec_idx >= 7].groupby("video_id").z
            f[f"vmean_{s}"] = w.video_id.map(act.mean())
            f[f"vmax_{s}"] = w.video_id.map(act.max())
            f[f"vstd_{s}"] = w.video_id.map(act.std()).fillna(0)
            f[f"zprev_{s}"] = z.groupby(w.video_id).shift(1).fillna(z)
            f[f"znext_{s}"] = z.groupby(w.video_id).shift(-1).fillna(z)
    if use_motion:
        f["motion"] = w.clip_motion
        base = w[w.sec_idx < 6].groupby("video_id").clip_motion.mean()
        f["motion_rel"] = w.clip_motion - w.video_id.map(base)
    return f


def run_stack(ctx, w: pd.DataFrame) -> dict:
    p = ctx.params
    srcs = SOURCE_SETS[p["source"]]
    X = stack_features(w, srcs, p["use_motion"], p["use_video"])
    y = w.target_h2.to_numpy()
    prob = np.zeros(len(w))
    models = {}
    for fold in range(5):
        ctx.check_stop()
        tr = (w.fold != fold).to_numpy()
        va = ~tr
        if p["model"] == "logreg":
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            m = make_pipeline(StandardScaler(), LogisticRegression(C=p["C"], max_iter=2000))
        else:
            import lightgbm as lgb
            m = lgb.LGBMClassifier(n_estimators=p["n_estimators"], learning_rate=p["lr"], num_leaves=p["num_leaves"],
                                   min_child_samples=p["min_child"], subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.8, reg_lambda=1.0, random_state=ctx.seed, n_jobs=1, verbose=-1)
        m.fit(X[tr], y[tr])
        prob[va] = m.predict_proba(X[va])[:, 1]
        models[fold] = m
    ctx.path("stack_models.pkl").write_bytes(pickle.dumps({"models": models, "features": list(X.columns), "params": p}))
    ctx.model("stack_models.pkl")
    rule = rule_rule(p)
    pred = decode(w, prob, rule)
    write_oof(ctx, w, prob, pred, rule, {"oof_feature_caveat": "stacker trained on earlier models' OOF logits (not nested)"})
    return {"validation": ["oof.csv", "decode.json"], "folds": 5}
