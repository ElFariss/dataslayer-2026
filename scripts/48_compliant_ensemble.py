"""Evaluate compliant per-window ablations and build leak-free calibrated ensembles.

Evaluates:
  1. All compliant single-window ablation families in compliant_results/
  2. Baseline compliant LoRAs (exp1, exp2b, 3-fold V-JEPA / DINOv3-7B LoRAs)
  3. Strict 5-fold-only compliant ensemble (100% fold-aligned)
  4. Full compliant ensemble (+ nested-Platt-calibrated 3-fold LoRAs, noting 3f/5f alignment)
  5. Writes held submission candidate submissions/sub_compliant_v1.csv (NEVER submits)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

P = Path(__file__).resolve().parent.parent


def macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.int64)
    out = []
    for c in (0, 1):
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        out.append(0.0 if tp == 0 else 2.0 * tp / (2 * tp + fp + fn))
    return float(0.5 * (out[0] + out[1]))


def logit_np(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-5, 1.0 - 1e-5)
    return np.log(p / (1.0 - p)).astype(np.float64)


def sigmoid_np(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def nested_cv_f1(y: np.ndarray, p: np.ndarray, folds: np.ndarray) -> tuple[float, list[float], np.ndarray]:
    oof_pred = np.zeros(len(y), dtype=np.int64)
    thrs = []
    for f in sorted(np.unique(folds)):
        tr = folds != f
        va = folds == f
        lo, hi = float(np.percentile(p[tr], 5)), float(np.percentile(p[tr], 95))
        ts = np.linspace(max(0.02, lo), min(0.98, hi), 97)
        bt = float(ts[int(np.argmax([macro_f1(y[tr], (p[tr] >= t).astype(np.int64)) for t in ts]))])
        thrs.append(bt)
        oof_pred[va] = (p[va] >= bt).astype(np.int64)
    return macro_f1(y, oof_pred), thrs, oof_pred


def platt_calibrate_nested(
    y: np.ndarray, z_oof: np.ndarray, z_te: np.ndarray, folds: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fit 1D Platt scaling (a*z + b) strictly inside fold != f; average test logits across folds."""
    cal_oof = np.zeros_like(z_oof, dtype=np.float64)
    cal_te = np.zeros_like(z_te, dtype=np.float64)
    uniq = sorted(np.unique(folds))
    for f in uniq:
        tr = folds != f
        va = folds == f
        lr = LogisticRegression(C=10.0, max_iter=1000)
        lr.fit(z_oof[tr, None], y[tr])
        p_va = np.clip(lr.predict_proba(z_oof[va, None])[:, 1], 1e-5, 1.0 - 1e-5)
        p_te = np.clip(lr.predict_proba(z_te[:, None])[:, 1], 1e-5, 1.0 - 1e-5)
        cal_oof[va] = logit_np(p_va)
        cal_te += logit_np(p_te) / len(uniq)
    return cal_oof, cal_te


def nested_blend_eval(
    y: np.ndarray,
    folds: np.ndarray,
    members: list[str],
    cal_oof: dict[str, np.ndarray],
    cal_te: dict[str, np.ndarray],
    weights: dict[str, float] | None = None,
) -> tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray]:
    if weights is None:
        w_vec = np.ones(len(members), dtype=np.float64) / len(members)
    else:
        w_vec = np.array([weights[m] for m in members], dtype=np.float64)
        w_vec /= w_vec.sum()
    z_o = sum(w_vec[i] * cal_oof[m] for i, m in enumerate(members))
    z_t = sum(w_vec[i] * cal_te[m] for i, m in enumerate(members))
    p_o = sigmoid_np(z_o)
    p_t = sigmoid_np(z_t)
    f1_nest, thrs, pred_o = nested_cv_f1(y, p_o, folds)
    f1_05 = macro_f1(y, (p_o >= 0.5).astype(int))
    auc = float(roc_auc_score(y, p_o))
    pred_t = (p_t >= float(np.mean(thrs))).astype(np.int64)
    return f1_nest, f1_05, auc, pred_o, pred_t, np.array(thrs)


def nested_stack_eval(
    y: np.ndarray,
    folds: np.ndarray,
    members: list[str],
    cal_oof: dict[str, np.ndarray],
    cal_te: dict[str, np.ndarray],
) -> tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_o = np.column_stack([cal_oof[m] for m in members])
    X_t = np.column_stack([cal_te[m] for m in members])
    p_o = np.zeros(len(y), dtype=np.float64)
    p_t = np.zeros(len(X_t), dtype=np.float64)
    coefs = []
    uniq = sorted(np.unique(folds))
    for f in uniq:
        tr = folds != f
        va = folds == f
        lr = LogisticRegression(C=0.25, max_iter=1000)
        lr.fit(X_o[tr], y[tr])
        p_o[va] = lr.predict_proba(X_o[va])[:, 1]
        p_t += lr.predict_proba(X_t)[:, 1] / len(uniq)
        coefs.append(np.maximum(lr.coef_[0], 0.0))
    f1_nest, thrs, pred_o = nested_cv_f1(y, p_o, folds)
    f1_05 = macro_f1(y, (p_o >= 0.5).astype(int))
    auc = float(roc_auc_score(y, p_o))
    pred_t = (p_t >= float(np.mean(thrs))).astype(np.int64)
    return f1_nest, f1_05, auc, pred_o, pred_t, np.mean(coefs, axis=0), np.array(thrs)


def behavior_summary(w: pd.DataFrame, y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    d = w.assign(err=(pred != y).astype(float), pos_pred=pred.astype(float))
    act = d[d.sec_idx >= 7]
    out = {}
    for b in ("Repeated_Peeking", "Using_Smartwatch", "Reading_Hidden_Notes", "Looking_Under_the_Desk", "Checking_Smartwatch"):
        sub = act[act.behavior == b]
        out[b] = round(float(sub.err.mean()), 4) if len(sub) else 0.0
    out["front"] = round(float(d[d.angle == "front"].err.mean()), 4)
    out["side"] = round(float(d[d.angle == "side"].err.mean()), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=str(P / "compliant_results"))
    ap.add_argument("--write-sub", action="store_true")
    ap.add_argument("--sub-out", default=str(P / "submissions/sub_compliant_v1.csv"))
    ap.add_argument("--recipe", default="auto", choices=["auto", "strict5f", "full_struct", "full_stack"])
    a = ap.parse_args()

    w = pd.read_csv(P / "campaign_data/windows.csv")
    te_ids = pd.read_csv(P / "stage_l40/test_ids.csv").iloc[:, 0].astype(str).to_numpy()
    clip_ids = w.clip_id.astype(str).to_numpy()
    y = w.target_h2.to_numpy().astype(np.int64)
    folds = w.fold.to_numpy().astype(np.int64)

    raw_oof: dict[str, np.ndarray] = {}
    raw_te: dict[str, np.ndarray] = {}
    run_counts: dict[str, int] = {}

    # 1. Existing compliant 5-fold LoRAs
    raw_oof["lora5:exp1"] = w.z_exp1.to_numpy().astype(np.float64)
    raw_te["lora5:exp1"] = logit_np(np.load(P / "stage_l40/exp1_dinov3_lora_test_probs.npy"))
    run_counts["lora5:exp1"] = 1

    raw_oof["lora5:exp2b"] = w.z_exp2b.to_numpy().astype(np.float64)
    raw_te["lora5:exp2b"] = logit_np(np.load(P / "stage_l40/exp2b_dinov3_lora_temporal_test_probs.npy"))
    run_counts["lora5:exp2b"] = 1

    # 2. Existing compliant 3-fold LoRAs
    lora3_tags = [
        "dino7b_lora3",
        "vjg_lora3",
        "vjg_lora3_rect_s22",
        "vjg_lora3_sq_k12_s33",
        "vjg_lora3_sq_k12_s44",
        "vjg_lora3_rect_k8_s55",
    ]
    for tag in lora3_tags:
        d = P / "colab_results" / tag
        if not (d / "oof.csv").exists() or not (d / "test_probs.csv").exists():
            continue
        o = pd.read_csv(d / "oof.csv").set_index("clip_id").loc[clip_ids, "prob"].to_numpy()
        t = pd.read_csv(d / "test_probs.csv").set_index("id").loc[te_ids, "prob"].to_numpy()
        if np.isnan(o).any() or np.isnan(t).any():
            continue
        raw_oof[f"lora3:{tag}"] = logit_np(o)
        raw_te[f"lora3:{tag}"] = logit_np(t)
        run_counts[f"lora3:{tag}"] = 1

    # 3. Compliant per-window neural & GBDT families in compliant_results/
    rdir = Path(a.results_dir)
    fams: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for rj in sorted(rdir.glob("*/result.json")):
        meta = json.loads(rj.read_text())
        if meta.get("partial"):
            continue
        d = rj.parent
        if not (d / "oof.csv").exists() or not (d / "test_probs.csv").exists():
            continue
        name = d.name
        base = name.rsplit("_s", 1)[0] if "_s" in name and name.rsplit("_s", 1)[1].isdigit() else name
        o = pd.read_csv(d / "oof.csv").set_index("clip_id").loc[clip_ids, "prob"].to_numpy()
        t = pd.read_csv(d / "test_probs.csv").set_index("id").loc[te_ids, "prob"].to_numpy()
        fams.setdefault(base, []).append((logit_np(o), logit_np(t)))

    for base, runs in fams.items():
        raw_oof[base] = np.mean([r[0] for r in runs], axis=0)
        raw_te[base] = np.mean([r[1] for r in runs], axis=0)
        run_counts[base] = len(runs)

    # Calibrate every member strictly inside each outer fold (nested Platt)
    cal_oof: dict[str, np.ndarray] = {}
    cal_te: dict[str, np.ndarray] = {}
    print("=== Single Compliant Families (Nested-CV Window Macro-F1 on target_h2) ===")
    print(f"{'Member':28s} {'Runs':>4s} {'F1_nest':>8s} {'F1@0.5':>8s} {'AUC':>7s} | {'Peek':>6s} {'UseSW':>6s} {'Read':>6s} {'ChkSW':>6s} {'Front':>6s} {'Side':>6s}")
    summary_rows = []
    for k in sorted(raw_oof.keys()):
        co, ct = platt_calibrate_nested(y, raw_oof[k], raw_te[k], folds)
        cal_oof[k] = co
        cal_te[k] = ct
        p_raw = sigmoid_np(raw_oof[k])
        f1_nest, _, pred_o = nested_cv_f1(y, p_raw, folds)
        f1_05 = macro_f1(y, (p_raw >= 0.5).astype(int))
        auc = float(roc_auc_score(y, p_raw))
        bs = behavior_summary(w, y, pred_o)
        summary_rows.append((f1_nest, k, run_counts[k], f1_nest, f1_05, auc, bs))

    for _, k, cnt, f1_n, f1_05, auc, bs in sorted(summary_rows, reverse=True):
        print(
            f"{k:28s} {cnt:4d} {f1_n:8.4f} {f1_05:8.4f} {auc:7.4f} | "
            f"{bs['Repeated_Peeking']:6.3f} {bs['Using_Smartwatch']:6.3f} {bs['Reading_Hidden_Notes']:6.3f} "
            f"{bs['Checking_Smartwatch']:6.3f} {bs['front']:6.3f} {bs['side']:6.3f}"
        )

    # Build ensembles
    print("\n=== Compliant Ensembles ===")
    ens_records = {}

    vjg_l3 = [k for k in raw_oof if k.startswith("lora3:vjg")]
    if vjg_l3:
        f1_n, f1_05, auc, po, pt, _ = nested_blend_eval(y, folds, vjg_l3, cal_oof, cal_te)
        ens_records["baseline_5_vjg_lora3"] = (f1_n, f1_05, auc, po, pt, vjg_l3)
        print(f"{'baseline_5_vjg_lora3':28s} F1_nest={f1_n:.4f} F1@0.5={f1_05:.4f} AUC={auc:.4f}")

    # Strict 5-fold members (core + diverse neural pool + kinematic GBDT pool)
    # Note: c8_gru_mp30 was an accidental exact duplicate of c7_gru_base (mp30 dropped by mod_order bug before fix), so exclude it!
    gbdt_pool = [m for m in ("gbdt_kinematic", "gbdt_kinematic_mp30") if m in raw_oof]
    c8_pool = sorted(k for k in raw_oof if k.startswith(("c8_", "c9_")) and "_ema" not in k and k != "c8_gru_mp30")
    vjg5_pool = sorted(k for k in raw_oof if k.startswith("vjg_jepa_h2_"))
    s5_core = [m for m in ("c6_combined", "c6_combined_gru", "c7_gru_base") if m in raw_oof] + c8_pool + gbdt_pool + vjg5_pool
    if not s5_core:
        cands = [k for k in raw_oof if not k.startswith("lora")]
        s5_core = sorted(cands, key=lambda k: -nested_cv_f1(y, sigmoid_np(raw_oof[k]), folds)[0])[:3]

    diverse_nn = [
        m for m in (
            "c6_combined", "c6_combined_gru", "c7_gru_base", "c7_both_base", "c7_rect_base",
            "c0_all_base", "c4_selfaug", "c5b_distill", "c2b_jepa_joint", "c3b_causal_iid", "c0_sam3d",
        )
        if m in raw_oof
    ] + c8_pool
    if diverse_nn:
        w_div5 = {m: 0.65 / len(diverse_nn) for m in diverse_nn}
        if gbdt_pool:
            for g in gbdt_pool:
                w_div5[g] = 0.35 / len(gbdt_pool)
        if vjg5_pool:
            # Give 5-fold pixel-space V-JEPA JEPA-LoRAs 25% weight when available
            for k in list(w_div5.keys()):
                w_div5[k] *= 0.75
            for v in vjg5_pool:
                w_div5[v] = 0.25 / len(vjg5_pool)
        div5_members = list(w_div5.keys())
        f1_n, f1_05, auc, po, pt, thrs = nested_blend_eval(y, folds, div5_members, cal_oof, cal_te, weights=w_div5)
        ens_records["strict5f_diverse"] = (f1_n, f1_05, auc, po, pt, div5_members)
        print(f"{'strict5f_diverse':28s} F1_nest={f1_n:.4f} F1@0.5={f1_05:.4f} AUC={auc:.4f} thr={np.mean(thrs):.3f}")

    if s5_core:
        f1_n, f1_05, auc, po, pt, thrs = nested_blend_eval(y, folds, s5_core, cal_oof, cal_te)
        ens_records["strict5f_new_only"] = (f1_n, f1_05, auc, po, pt, s5_core)
        print(f"{'strict5f_new_only':28s} F1_nest={f1_n:.4f} F1@0.5={f1_05:.4f} AUC={auc:.4f} thr={np.mean(thrs):.3f} members={s5_core}")

    s5_all = sorted(set(s5_core + diverse_nn + [m for m in ("lora5:exp1", "lora5:exp2b") if m in raw_oof]))
    if len(s5_all) > len(s5_core):
        f1_n, f1_05, auc, po, pt, thrs = nested_blend_eval(y, folds, s5_all, cal_oof, cal_te)
        ens_records["strict5f_eq"] = (f1_n, f1_05, auc, po, pt, s5_all)
        print(f"{'strict5f_eq':28s} F1_nest={f1_n:.4f} F1@0.5={f1_05:.4f} AUC={auc:.4f} thr={np.mean(thrs):.3f}")

        f1_n, f1_05, auc, po, pt, coefs, thrs = nested_stack_eval(y, folds, s5_all, cal_oof, cal_te)
        ens_records["strict5f_stack"] = (f1_n, f1_05, auc, po, pt, s5_all)
        print(f"{'strict5f_stack':28s} F1_nest={f1_n:.4f} F1@0.5={f1_05:.4f} AUC={auc:.4f} thr={np.mean(thrs):.3f}")

    # Full ensemble (adds 3-fold calibrated LoRAs; note 3f vs 5f split alignment caveat)
    all_l3 = [k for k in raw_oof if k.startswith("lora3:")]
    if all_l3 and s5_core:
        # Group-balanced structural weights: 0.45 diverse new neural, 0.17 gbdt, 0.08 5f-dino, 0.23 3f-vjepa, 0.07 3f-dino7b
        w_struct = {}
        nn_pool = diverse_nn if diverse_nn else [m for m in s5_core if m not in gbdt_pool]
        for m in nn_pool:
            w_struct[m] = 0.45 / max(1, len(nn_pool))
        for g in gbdt_pool:
            w_struct[g] = 0.17 / max(1, len(gbdt_pool))
        for m in ("lora5:exp1", "lora5:exp2b"):
            if m in raw_oof:
                w_struct[m] = 0.04
        for m in vjg_l3:
            w_struct[m] = 0.23 / max(1, len(vjg_l3))
        if "lora3:dino7b_lora3" in raw_oof:
            w_struct["lora3:dino7b_lora3"] = 0.07
        for v in vjg5_pool:
            w_struct[v] = 0.18 / max(1, len(vjg5_pool))
        full_members = list(w_struct.keys())
        f1_n, f1_05, auc, po, pt, thrs = nested_blend_eval(y, folds, full_members, cal_oof, cal_te, weights=w_struct)
        ens_records["full_struct"] = (f1_n, f1_05, auc, po, pt, full_members)
        print(f"{'full_struct (3f+5f)':28s} F1_nest={f1_n:.4f} F1@0.5={f1_05:.4f} AUC={auc:.4f} thr={np.mean(thrs):.3f}")

        f1_n, f1_05, auc, po, pt, coefs, thrs = nested_stack_eval(y, folds, full_members, cal_oof, cal_te)
        ens_records["full_stack (3f+5f)"] = (f1_n, f1_05, auc, po, pt, full_members)
        print(f"{'full_stack (3f+5f)':28s} F1_nest={f1_n:.4f} F1@0.5={f1_05:.4f} AUC={auc:.4f} thr={np.mean(thrs):.3f}")

    # Behavior comparison of best strict5f & full vs baseline_5_vjg_lora3
    print("\n=== Error Breakdown (sec>=7 behavior error rates & angle errors) ===")
    for tag in ("baseline_5_vjg_lora3", "strict5f_diverse", "strict5f_new_only", "strict5f_eq", "strict5f_stack", "full_struct", "full_stack (3f+5f)"):
        if tag in ens_records:
            f1_n, _, auc, po, pt, _ = ens_records[tag]
            bs = behavior_summary(w, y, po)
            print(f"  {tag:24s} F1={f1_n:.4f} AUC={auc:.4f} test_pos={pt.mean():.3f} | {bs}")

    if a.write_sub:
        if a.recipe == "strict5f":
            chosen_key = "strict5f_stack" if "strict5f_stack" in ens_records else "strict5f_eq"
        elif a.recipe == "full_struct":
            chosen_key = "full_struct"
        elif a.recipe == "full_stack":
            chosen_key = "full_stack (3f+5f)"
        else:
            # auto: pick highest nested F1 among structural/stacked ensembles
            cands = [k for k in ("full_struct", "full_stack (3f+5f)", "strict5f_stack", "strict5f_eq", "strict5f_new_only") if k in ens_records]
            chosen_key = max(cands, key=lambda k: ens_records[k][0])
        f1_n, f1_05, auc, po, pred_t, members = ens_records[chosen_key]
        sub = pd.DataFrame({"id": te_ids, "label": pred_t.astype(int)})
        assert len(sub) == 1515 and sub.id.is_unique and sub.label.isin([0, 1]).all() and not sub.isna().any().any()
        out_sub = Path(a.sub_out)
        out_sub.parent.mkdir(parents=True, exist_ok=True)
        sub.to_csv(out_sub, index=False)
        print(f"\nWrote HELD submission {out_sub} using '{chosen_key}' (F1_nest={f1_n:.4f}, AUC={auc:.4f}, test_pos={int(sub.label.sum())}/1515 = {sub.label.mean():.3f})")


if __name__ == "__main__":
    main()
