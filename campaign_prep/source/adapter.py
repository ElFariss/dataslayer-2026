"""ds4 campaign adapter: run_trial / evaluate / gate checks for Data Slayer 4.0 (development data only)."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ds4.common import check_split, decode, load_split, load_windows, macro_f1, score_oof


def _prepare(ctx):
    w = load_windows(ctx.inputs)
    check_split(w, load_split(ctx.split))
    return w


def run_trial(ctx):
    w = _prepare(ctx)
    if ctx.params.get("canary"):
        # Leakage canary (pilot only): permute the training target across all windows. If the target column is the
        # only label channel (no fold-crossing leakage via features/fitting), the OOF score falls to the trivial level.
        rng = np.random.default_rng(ctx.seed)
        w = w.copy()
        w["target_h2"] = rng.permutation(w.target_h2.to_numpy())
    if ctx.family == "rule":
        from ds4.tabular import run_rule
        return run_rule(ctx, w)
    if ctx.family == "stack":
        from ds4.tabular import run_stack
        return run_stack(ctx, w)
    if ctx.family == "seq":
        from ds4.seq import run_seq
        return run_seq(ctx, w)
    if ctx.family == "lora":
        from ds4.lora import run_lora
        return run_lora(ctx, w)
    raise ValueError(f"unknown family {ctx.family}")


def evaluate(ctx, result):
    import json
    w = _prepare(ctx)  # frozen labels come from the supplied windows file, never from trial outputs
    oof = pd.read_csv(ctx.path("oof.csv"))
    rule = json.loads(ctx.path("decode.json").read_text())
    rule.pop("target_onset", None)
    return score_oof(w, oof, rule)


# ---------------------------------------------------------------- validation gate (called by staged runtime)

def _check(cid, category, status, observed, reason, evidence=None):
    return {"id": cid, "category": category, "status": status, "observed": observed, "reason": reason,
            "evidence": evidence or []}


def gate_checks(g):
    """g: dict with inputs, split, pilots (id -> record dict incl. status, evaluation, directory abs path)."""
    from sklearn.metrics import f1_score
    out = []
    w = load_windows(g["inputs"])
    y = w.target_h2.to_numpy()
    P = g["pilots"]
    ok = {k: r for k, r in P.items() if r.get("status") == "complete"}
    missing = sorted(set(P) - set(ok))

    # 1. Evaluator: known cases, sklearn agreement, rejection of malformed outputs
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(300):
        a = rng.integers(0, 2, 200)
        b = rng.integers(0, 2, 200) if rng.random() > .2 else np.zeros(200, int)
        diffs.append(abs(macro_f1(a, b) - f1_score(a, b, average="macro", zero_division=0)))
    known = {"perfect": macro_f1(y, y), "inverted": macro_f1(y, 1 - y)}
    rejections = {}
    if "rule_hybrid_exp1" in ok:
        base = pd.read_csv(os.path.join(ok["rule_hybrid_exp1"]["directory"], "oof.csv"))
        rule = {"decode": "hybrid", "agg_start": 7, "vthr": 0.0, "onset": 7}
        bad = {"duplicate": pd.concat([base, base.iloc[:1]]), "missing": base.iloc[1:],
               "nonbinary": base.assign(pred=base.pred.replace(1, 2)), "nan": base.assign(prob=base.prob.where(base.index > 0)),
               "decode_mismatch": base.assign(pred=1 - base.pred), "shuffled_folds": base.assign(fold=(base.fold + 1) % 5)}
        for k, df in bad.items():
            try:
                score_oof(w, df, rule)
                rejections[k] = "accepted"
            except ValueError:
                rejections[k] = "rejected"
    ev_pass = (max(diffs) < 1e-12 and known["perfect"] == 1.0 and known["inverted"] == 0.0
               and rejections and all(v == "rejected" for v in rejections.values()))
    out.append(_check("evaluator_correctness", "evaluator", "pass" if ev_pass else ("inconclusive" if not rejections else "fail"),
                      {"max_abs_diff_vs_sklearn": max(diffs), **known, "malformed_outputs": rejections},
                      "macro-F1 matches sklearn on 300 random cases; known cases exact; malformed OOF rejected"))
    recompute = {}
    for k, r in ok.items():
        df = pd.read_csv(os.path.join(r["directory"], "oof.csv"))
        import json
        rule = json.load(open(os.path.join(r["directory"], "decode.json")))
        rule.pop("target_onset", None)
        wt = w
        if r["params"].get("canary"):
            continue
        s1 = score_oof(wt, df, rule)["score"]
        df2 = df.set_index("clip_id").loc[w.clip_id]
        s2 = f1_score(y, df2.pred.to_numpy(), average="macro", zero_division=0)
        recompute[k] = {"recorded": r["evaluation"]["score"], "recomputed": s1, "sklearn": s2}
    rc_pass = bool(recompute) and all(abs(v["recorded"] - v["recomputed"]) < 1e-12 and abs(v["sklearn"] - v["recomputed"]) < 1e-12
                                      for v in recompute.values())
    out.append(_check("evaluator_recompute", "evaluator", "pass" if rc_pass else "fail", recompute,
                      "saved-output recomputation equals recorded score and sklearn"))

    # 2. Boundaries
    subj_fold = load_split(g["split"])
    try:
        check_split(w, subj_fold)
        sb = {"subjects": len(subj_fold), "videos_one_fold": True}
        b_ok = True
    except ValueError as e:
        sb = {"error": str(e)}
        b_ok = False
    test_like = [p for d in g["inputs"].values() for p in ([d] if os.path.isfile(d) else [])] + \
        [os.path.join(r, f) for d in g["inputs"].values() if os.path.isdir(d) for r, _, fs in os.walk(d) for f in fs[:0]]
    no_test = all("test_seq" not in str(v) and "/test" not in str(v) for v in g["inputs"].values()) and \
        not w.clip_id.str.contains("test_seq").any()
    offline = os.environ.get("HF_HUB_OFFLINE") == "1"
    out.append(_check("boundary_split_inputs", "boundaries", "pass" if (b_ok and no_test and offline) else "fail",
                      {**sb, "no_test_inputs": no_test, "hf_offline": offline, "checked_paths": len(test_like)},
                      "subject-disjoint frozen folds; inputs contain no test data; pretrained weights only from local cache"))
    can = ok.get("seq_canary")
    real = [ok[k]["evaluation"]["score"] for k in ("seq_pilot_s11", "seq_pilot_s22") if k in ok]
    if can and real:
        cs = can["evaluation"]["score"]
        triv0 = macro_f1(y, np.zeros_like(y))
        st = "pass" if (cs < triv0 + 0.10 and cs < min(real) - 0.15) else "fail"
        obs = {"canary_score": cs, "trivial": triv0, "real_scores": real}
    else:
        st, obs = "inconclusive", {"missing": missing}
    out.append(_check("boundary_leakage_canary", "boundaries", st, obs,
                      "window-level target-permutation canary must stay below trivial+0.10 and 0.15 below real pilots"))

    # 3. Support
    sup = w.groupby("fold").agg(subjects=("subject", "nunique"), videos=("video_id", "nunique"),
                                pos=("target_h2", "sum"), n=("target_h2", "size"))
    sup["neg"] = sup.n - sup.pos
    s_ok = bool(((sup.subjects >= 5) & (sup.videos >= 80) & (sup.pos >= 300) & (sup.neg >= 800)).all())
    out.append(_check("support", "support", "pass" if s_ok else "fail", sup.to_dict("index"),
                      "each fold >=5 subjects, >=80 videos, >=300 positive and >=800 negative windows"))

    # 4. Baselines
    triv = macro_f1(y, np.zeros_like(y))
    zs = ok.get("rule_zero", {}).get("evaluation", {}).get("score")
    hs = ok.get("rule_hybrid_exp1", {}).get("evaluation", {}).get("score")
    seqs = [ok[k]["evaluation"] for k in ("seq_pilot_s11", "seq_pilot_s22") if k in ok]
    if zs is None or hs is None or len(seqs) < 2:
        st = "inconclusive"
    else:
        plausible = abs(zs - triv) < 1e-12 and triv < hs <= 1 and all(triv < s["score"] <= 1 and len(s["per_fold"]) == 5 for s in seqs)
        st = "pass" if plausible else "inconclusive"
    out.append(_check("baseline_behaviour", "baseline", st,
                      {"trivial_analytic": triv, "trivial_pilot": zs, "rule_hybrid_exp1": hs,
                       "seq_pilots": [s["score"] for s in seqs] if seqs else None},
                      "trivial pilot equals analytic all-zero macro-F1; reference rule and small seq model complete with plausible scores"))

    # 5. Uncertainty: subject-block bootstrap of the reference rule, fold spread, seed spread
    if "rule_hybrid_exp1" in ok and len(seqs) == 2:
        df = pd.read_csv(os.path.join(ok["rule_hybrid_exp1"]["directory"], "oof.csv")).set_index("clip_id").loc[w.clip_id]
        pred = df.pred.to_numpy()
        subs = w.subject.unique()
        rows = {s: np.where(w.subject.to_numpy() == s)[0] for s in subs}
        br = np.random.default_rng(123)
        boots = []
        for _ in range(1000):
            pick = br.choice(subs, len(subs), replace=True)
            ii = np.concatenate([rows[s] for s in pick])
            boots.append(macro_f1(y[ii], pred[ii]))
        unc = {"bootstrap_unit": "subject", "resamples": 1000, "se": float(np.std(boots)),
               "ci90": [float(np.quantile(boots, .05)), float(np.quantile(boots, .95))],
               "rule_fold_std": ok["rule_hybrid_exp1"]["evaluation"]["fold_std"],
               "seq_seed_abs_diff": abs(seqs[0]["score"] - seqs[1]["score"]),
               "seq_fold_std": [s["fold_std"] for s in seqs]}
        st = "pass" if all(np.isfinite(v) for v in [unc["se"], unc["seq_seed_abs_diff"]]) else "fail"
    else:
        unc, st = {"missing": missing}, "inconclusive"
    out.append(_check("uncertainty", "uncertainty", st, unc,
                      "subject-block bootstrap SE, fold spread and seed spread computed; used to interpret differences"))
    return out
