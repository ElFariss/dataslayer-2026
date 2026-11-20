"""Build and run the non-dominated-research (NSGA-II score vs novelty) Pareto audit
for all strictly compliant 5-fold Data Slayer 4.0 per-window experiments.

Recomputes every score directly from saved oof.csv files on disk, emits:
  - pareto_research/descriptors.json       (frozen 6-group structural schema)
  - pareto_research/archive_strict5f.json  (all completed 5-fold designs)
  - pareto_research/pending_strict5f.json  (active L40 runs)
  - pareto_research/proposals_r{N}.json    (grounded candidate proposals)
And invokes the non-dominated-research calculator (search.py rank / distance / select)
to produce reproducible Pareto fronts, crowding distances, novelty scores, and batch selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

P = Path(__file__).resolve().parent.parent
SKILL_SEARCH = Path("/home/parasite/.gemini/config/skills/non-dominated-research/scripts/search.py")
OUT_DIR = P / "pareto_research"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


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


def nested_cv_f1(y: np.ndarray, p: np.ndarray, folds: np.ndarray) -> float:
    oof_pred = np.zeros(len(y), dtype=np.int64)
    for f in sorted(np.unique(folds)):
        tr = folds != f
        va = folds == f
        lo, hi = float(np.percentile(p[tr], 5)), float(np.percentile(p[tr], 95))
        ts = np.linspace(max(0.02, lo), min(0.98, hi), 97)
        bt = float(ts[int(np.argmax([macro_f1(y[tr], (p[tr] >= t).astype(np.int64)) for t in ts]))])
        oof_pred[va] = (p[va] >= bt).astype(np.int64)
    return macro_f1(y, oof_pred)


DESCRIPTOR_SCHEMA = {
    "schema_version": 1,
    "id": "ds4-compliant-win-v1",
    "description": (
        "Frozen 6-group structural descriptor schema for strictly compliant single-window "
        "Data Slayer 4.0 exam-cheating classification on 5-fold GroupKFold (target_h2)."
    ),
    "groups": [
        {
            "name": "model_architecture",
            "weight": 1,
            "fields": [
                {
                    "name": "model_family",
                    "type": "categorical",
                    "choices": ["linear", "tree", "neural", "hybrid"],
                },
                {
                    "name": "architecture_stages",
                    "type": "set",
                    "choices": [
                        "dual_path_stream_encoder",
                        "transformer_1l",
                        "bigru_1l",
                        "dilated_tcn",
                        "cross_modal_attention",
                        "vjepa2_vitg_lora",
                        "vjepa2_native_predictor",
                        "dinov3_vitl_lora",
                        "attentive_pooler",
                        "lgbm_bin",
                        "lgbm_beh9",
                        "catboost_bin",
                        "linear_probe",
                    ],
                },
                {
                    "name": "architecture_edges",
                    "type": "set",
                    "choices": [
                        "stream->transformer->att_pool",
                        "stream->bigru->att_pool",
                        "stream->tcn->att_pool",
                        "stream->win_stats->fuse",
                        "streams->cross_modal_attn->head_bin_beh9",
                        "pixels->vitg_lora->pooler->head_bin_beh9",
                        "pixels->vitg_lora->predictor->jepa_loss",
                        "pixels->dinov3_lora->head_bin",
                        "tab_stats->lgbm_bin_beh9_cat",
                    ],
                },
            ],
        },
        {
            "name": "representations",
            "weight": 1,
            "fields": [
                {
                    "name": "representations",
                    "type": "set",
                    "choices": [
                        "sam3d_body_8fps",
                        "wilor360_hands_16fps",
                        "mp_image_10fps",
                        "mp30_isolated_30fps",
                        "vjepa_sq384_tmean",
                        "vjepa_rect_tmean",
                        "raw_pixels_rect256",
                        "raw_pixels_sq384",
                        "raw_pixels_dino",
                    ],
                }
            ],
        },
        {
            "name": "features",
            "weight": 1,
            "fields": [
                {
                    "name": "feature_groups",
                    "type": "set",
                    "choices": [
                        "temporal_seq_diff",
                        "window_summary_stats_4",
                        "window_kinematic_stats_9",
                        "within_window_mp30_signals_28",
                        "body_centered_mp30_coords",
                        "fold_pca_coords",
                        "pixel_spatiotemporal_tubes",
                        "pixel_spatial_frames",
                    ],
                }
            ],
        },
        {
            "name": "preprocessing",
            "weight": 1,
            "fields": [
                {
                    "name": "preprocessing_stages",
                    "type": "set",
                    "choices": [
                        "fold_zscore_clip",
                        "mod_specific_in_drop",
                        "mixup_04",
                        "self_aug_mod_span_chan_warp",
                        "fgm_adv_perturb",
                        "phase_safe_jitter_12f",
                        "aspect_16_9_body_scale",
                        "per_fold_pca",
                        "imagenet_norm",
                    ],
                }
            ],
        },
        {
            "name": "training_recipe",
            "weight": 1,
            "fields": [
                {
                    "name": "training_objective",
                    "type": "categorical",
                    "choices": [
                        "bce_beh9_sup",
                        "bce_beh9_jepa_within",
                        "bce_beh9_jepa_stage1_ssl",
                        "bce_beh9_jepa_joint",
                        "bce_beh9_causal_grouped",
                        "bce_beh9_causal_iid",
                        "bce_beh9_selfaug_ema",
                        "bce_beh9_distill",
                        "bce_beh9_combined_jepa_causal_selfaug",
                        "bce_beh9_jepa_causal",
                        "gbdt_bin_beh9_cat",
                        "pixel_lora_sup",
                        "pixel_lora_jepa_distill",
                    ],
                },
                {
                    "name": "training_schedule",
                    "type": "categorical",
                    "choices": [
                        "adamw_cosine_8ep",
                        "adamw_cosine_12ep",
                        "adamw_cosine_ssl_2stage",
                        "adamw_cosine_3ep_lora",
                        "gbdt_fixed_trees",
                    ],
                },
                {
                    "name": "eval_weights",
                    "type": "categorical",
                    "choices": [
                        "online_weights",
                        "ema_weights",
                        "tree_ensemble",
                    ],
                },
                {
                    "name": "learning_rate",
                    "type": "number",
                    "scale": "log",
                    "min": 1e-5,
                    "max": 1e-1,
                    "when": {"model_family": ["neural", "hybrid"]},
                },
            ],
        },
        {
            "name": "inference_composition",
            "weight": 1,
            "fields": [
                {
                    "name": "inference_stages",
                    "type": "set",
                    "choices": [
                        "single_window_forward",
                        "bin_beh9_prob_avg",
                        "bin_prob_only",
                        "gbdt_3model_prob_avg",
                        "nested_oof_threshold",
                    ],
                },
                {
                    "name": "inference_edges",
                    "type": "set",
                    "choices": [
                        "single_window->bin_beh9_avg->thr",
                        "single_window->bin_prob->thr",
                        "single_window->gbdt_3avg->thr",
                    ],
                },
            ],
        },
    ],
}


def nn_design(
    enc: str,
    reps: list[str],
    objective: str,
    *,
    schedule: str = "adamw_cosine_8ep",
    lr: float = 3e-4,
    eval_weights: str = "online_weights",
    self_aug: bool = False,
    mp30: bool = False,
) -> dict:
    enc_stage = {"transformer": "transformer_1l", "gru": "bigru_1l", "tcn": "dilated_tcn"}[enc]
    enc_edge = {
        "transformer": "stream->transformer->att_pool",
        "gru": "stream->bigru->att_pool",
        "tcn": "stream->tcn->att_pool",
    }[enc]
    feats = ["temporal_seq_diff", "window_summary_stats_4"]
    pre = ["fold_zscore_clip", "mod_specific_in_drop", "mixup_04"]
    if mp30:
        feats += ["within_window_mp30_signals_28", "body_centered_mp30_coords"]
        pre += ["aspect_16_9_body_scale"]
    if self_aug:
        pre += ["self_aug_mod_span_chan_warp", "fgm_adv_perturb"]
    return {
        "model_family": "neural",
        "architecture_stages": ["dual_path_stream_encoder", enc_stage, "cross_modal_attention"],
        "architecture_edges": [enc_edge, "stream->win_stats->fuse", "streams->cross_modal_attn->head_bin_beh9"],
        "representations": reps,
        "feature_groups": feats,
        "preprocessing_stages": pre,
        "training_objective": objective,
        "training_schedule": schedule,
        "eval_weights": eval_weights,
        "learning_rate": lr,
        "inference_stages": ["single_window_forward", "bin_beh9_prob_avg", "nested_oof_threshold"],
        "inference_edges": ["single_window->bin_beh9_avg->thr"],
    }


def gbdt_design(mp30: bool = False) -> dict:
    reps = ["sam3d_body_8fps", "wilor360_hands_16fps", "mp_image_10fps"]
    feats = ["window_kinematic_stats_9", "fold_pca_coords"]
    pre = ["per_fold_pca"]
    if mp30:
        reps.append("mp30_isolated_30fps")
        feats += ["within_window_mp30_signals_28", "body_centered_mp30_coords"]
        pre += ["aspect_16_9_body_scale"]
    return {
        "model_family": "tree",
        "architecture_stages": ["lgbm_bin", "lgbm_beh9", "catboost_bin"],
        "architecture_edges": ["tab_stats->lgbm_bin_beh9_cat"],
        "representations": reps,
        "feature_groups": feats,
        "preprocessing_stages": pre,
        "training_objective": "gbdt_bin_beh9_cat",
        "training_schedule": "gbdt_fixed_trees",
        "eval_weights": "tree_ensemble",
        "inference_stages": ["single_window_forward", "gbdt_3model_prob_avg", "nested_oof_threshold"],
        "inference_edges": ["single_window->gbdt_3avg->thr"],
    }


def vjepa_lora_design(res_rep: str) -> dict:
    return {
        "model_family": "neural",
        "architecture_stages": ["vjepa2_vitg_lora", "vjepa2_native_predictor", "attentive_pooler"],
        "architecture_edges": [
            "pixels->vitg_lora->pooler->head_bin_beh9",
            "pixels->vitg_lora->predictor->jepa_loss",
        ],
        "representations": [res_rep],
        "feature_groups": ["pixel_spatiotemporal_tubes"],
        "preprocessing_stages": ["imagenet_norm", "phase_safe_jitter_12f"],
        "training_objective": "pixel_lora_jepa_distill",
        "training_schedule": "adamw_cosine_3ep_lora",
        "eval_weights": "online_weights",
        "learning_rate": 2e-4,
        "inference_stages": ["single_window_forward", "bin_beh9_prob_avg", "nested_oof_threshold"],
        "inference_edges": ["single_window->bin_beh9_avg->thr"],
    }


def dinov3_lora_design(name: str) -> dict:
    return {
        "model_family": "neural",
        "architecture_stages": ["dinov3_vitl_lora"],
        "architecture_edges": ["pixels->dinov3_lora->head_bin"],
        "representations": ["raw_pixels_dino"],
        "feature_groups": ["pixel_spatial_frames" if name == "lora5:exp1" else "pixel_spatiotemporal_tubes"],
        "preprocessing_stages": ["imagenet_norm"],
        "training_objective": "pixel_lora_sup",
        "training_schedule": "adamw_cosine_3ep_lora",
        "eval_weights": "online_weights",
        "learning_rate": 1e-4 if name == "lora5:exp1" else 2e-4,
        "inference_stages": ["single_window_forward", "bin_prob_only", "nested_oof_threshold"],
        "inference_edges": ["single_window->bin_prob->thr"],
    }


ALL4_SQ = ["sam3d_body_8fps", "wilor360_hands_16fps", "mp_image_10fps", "vjepa_sq384_tmean"]
ALL4_RECT = ["sam3d_body_8fps", "wilor360_hands_16fps", "mp_image_10fps", "vjepa_rect_tmean"]
ALL4_BOTH = ["sam3d_body_8fps", "wilor360_hands_16fps", "mp_image_10fps", "vjepa_sq384_tmean", "vjepa_rect_tmean"]
ALL5_MP30_SQ = ALL4_SQ + ["mp30_isolated_30fps"]
ALL5_MP30_BOTH = ALL4_BOTH + ["mp30_isolated_30fps"]


DESIGN_CATALOG: dict[str, tuple[dict, str, str]] = {
    "gbdt_kinematic": (gbdt_design(mp30=False), "baseline", "Kinematic GBDT (LGBM bin/beh9 + CatBoost) on sam3d+wilor+mp + fold PCA"),
    "gbdt_kinematic_mp30": (gbdt_design(mp30=True), "mutation", "Add strictly per-window 30 fps isolated MediaPipe signals + body coords to kinematic GBDT"),
    "c0_all_base": (nn_design("transformer", ALL4_SQ, "bce_beh9_sup"), "baseline", "Dual-path 1L Transformer + window stats + Mixup 0.4 on all 4 modalities"),
    "c0_sam3d": (nn_design("transformer", ["sam3d_body_8fps"], "bce_beh9_sup"), "baseline", "SAM 3D Body only dual-path Transformer"),
    "c0_s3d_vjepa": (nn_design("transformer", ["sam3d_body_8fps", "vjepa_sq384_tmean"], "bce_beh9_sup"), "mutation", "SAM 3D + V-JEPA sq384 dual-path Transformer"),
    "c0_vjepa_mp": (nn_design("transformer", ["mp_image_10fps", "vjepa_sq384_tmean"], "bce_beh9_sup"), "mutation", "MediaPipe + V-JEPA sq384 dual-path Transformer"),
    "c1_jepa_within": (nn_design("transformer", ALL4_SQ, "bce_beh9_jepa_within"), "ai_hypothesis", "Add within-window causal AR + half-window future JEPA prediction"),
    "c2_jepa_future": (nn_design("transformer", ALL4_SQ, "bce_beh9_jepa_stage1_ssl", schedule="adamw_cosine_ssl_2stage"), "ai_hypothesis", "2-stage SSL pretraining + cross-second future JEPA (negative evidence: subject collapse)"),
    "c2b_jepa_joint": (nn_design("transformer", ALL4_SQ, "bce_beh9_jepa_joint"), "mutation", "Joint single-stage within + cross-modal + privileged future JEPA"),
    "c3_causal": (nn_design("transformer", ALL4_SQ, "bce_beh9_causal_grouped"), "ai_hypothesis", "Counterfactual SupCon + GRL with 4-subject grouped batches (negative evidence: broke Mixup)"),
    "c3b_causal_iid": (nn_design("transformer", ALL4_SQ, "bce_beh9_causal_iid"), "mutation", "Counterfactual (subject, angle) SupCon + GRL with i.i.d. batching"),
    "c4_selfaug": (nn_design("transformer", ALL4_SQ, "bce_beh9_selfaug_ema", self_aug=True), "ai_hypothesis", "Modality/span/channel dropout + speed warp + FGM adversarial + EMA consistency"),
    "c5b_distill": (nn_design("transformer", ALL4_SQ, "bce_beh9_distill"), "ai_hypothesis", "Fold-strict 4-way inner-CV cross-second teacher distillation"),
    "c6_combined": (nn_design("transformer", ALL4_SQ, "bce_beh9_combined_jepa_causal_selfaug", self_aug=True), "crossover", "Combined Transformer: self-aug + joint JEPA + i.i.d. causal invariance"),
    "c6_combined_gru": (nn_design("gru", ALL4_SQ, "bce_beh9_combined_jepa_causal_selfaug", self_aug=True), "crossover", "Combined BiGRU: self-aug + joint JEPA + i.i.d. causal invariance"),
    "c7_gru_base": (nn_design("gru", ALL4_SQ, "bce_beh9_sup"), "mutation", "Dual-path 1L BiGRU baseline on all 4 sq384 modalities"),
    "c7_rect_base": (nn_design("transformer", ALL4_RECT, "bce_beh9_sup"), "mutation", "Dual-path Transformer using rectangular V-JEPA embeddings (16:9)"),
    "c7_both_base": (nn_design("transformer", ALL4_BOTH, "bce_beh9_sup"), "crossover", "Dual-path Transformer fusing both sq384 and rect V-JEPA embeddings"),
    "c7_tf_jepa_ema": (nn_design("transformer", ALL4_SQ, "bce_beh9_jepa_joint", eval_weights="ema_weights"), "mutation", "Joint JEPA Transformer evaluated with EMA Mean-Teacher weights"),
    "c7_tf_causal_ema": (nn_design("transformer", ALL4_SQ, "bce_beh9_causal_iid", eval_weights="ema_weights"), "mutation", "Causal i.i.d. Transformer evaluated with EMA weights"),
    "c7_tf_selfaug_ema": (nn_design("transformer", ALL4_SQ, "bce_beh9_selfaug_ema", self_aug=True, eval_weights="ema_weights"), "mutation", "Self-aug Transformer evaluated with EMA weights"),
    "c7_gru_selfaug_ema": (nn_design("gru", ALL4_SQ, "bce_beh9_selfaug_ema", self_aug=True, eval_weights="ema_weights"), "mutation", "Self-aug BiGRU evaluated with EMA weights"),
    "c7_pose_ema": (nn_design("transformer", ["sam3d_body_8fps", "wilor360_hands_16fps", "mp_image_10fps"], "bce_beh9_selfaug_ema", self_aug=True, eval_weights="ema_weights"), "mutation", "Pure pose/kinematic Transformer (no V-JEPA) with EMA weights"),
    # Note: c8_* ran before the mod_order bugfix, so they used the 4 sq384/both modalities (no mp30);
    # c8_gru_mp30 was an exact duplicate of c7_gru_base and is omitted from DESIGN_CATALOG so it cannot inflate novelty.
    "c8_tcn_mp30": (nn_design("tcn", ALL4_SQ, "bce_beh9_sup", mp30=False), "ai_hypothesis", "Dilated multi-scale 1D TCN on 4 modalities (sq384); mp30 omitted due to pre-fix mod_order bug"),
    "c8_tf_mp30_causal_jepa": (nn_design("transformer", ALL4_SQ, "bce_beh9_jepa_causal", mp30=False), "crossover", "Transformer combining causal i.i.d. + joint JEPA on 4 modalities (pre-fix mod_order)"),
    "c8_tcn_mp30_both_selfaug": (nn_design("tcn", ALL4_BOTH, "bce_beh9_selfaug_ema", self_aug=True, mp30=False), "crossover", "Dilated TCN + sq384+rect V-JEPA + self-aug (pre-fix mod_order)"),
    "c9_tcn_mp30": (nn_design("tcn", ALL5_MP30_SQ, "bce_beh9_sup", mp30=True), "mutation", "Dilated multi-scale 1D TCN with real 30 fps isolated mp30 stream (post mod_order fix)"),
    "c9_tcn_mp30_causal_jepa": (nn_design("tcn", ALL5_MP30_SQ, "bce_beh9_jepa_causal", mp30=True), "crossover", "Dilated TCN + causal i.i.d. + joint JEPA + real 30 fps mp30 stream"),
    "c9_tcn_both": (nn_design("tcn", ALL5_MP30_BOTH, "bce_beh9_sup", mp30=True), "crossover", "Dilated TCN + sq384+rect V-JEPA + real 30 fps mp30 stream"),
    "c9_gru_mp30": (nn_design("gru", ALL5_MP30_SQ, "bce_beh9_sup", mp30=True), "mutation", "BiGRU + real 30 fps isolated mp30 stream (post mod_order fix)"),
    "vjg_jepa_h2_rect256": (vjepa_lora_design("raw_pixels_rect256"), "ai_hypothesis", "Level-2 pixel-space V-JEPA 2 ViT-g LoRA + native VJEPA2Predictor JEPA (256x448)"),
    "vjg_jepa_h2_sq384": (vjepa_lora_design("raw_pixels_sq384"), "ai_hypothesis", "Level-2 pixel-space V-JEPA 2 ViT-g LoRA + native VJEPA2Predictor JEPA (384x384)"),
    "lora5:exp1": (dinov3_lora_design("lora5:exp1"), "baseline", "5-fold DINOv3 ViT-L LoRA spatial frames baseline"),
    "lora5:exp2b": (dinov3_lora_design("lora5:exp2b"), "baseline", "5-fold DINOv3 ViT-L LoRA spatio-temporal baseline"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--select", action="store_true")
    a = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    schema_path = OUT_DIR / "descriptors.json"
    schema_bytes = (json.dumps(DESCRIPTOR_SCHEMA, indent=2) + "\n").encode("utf-8")
    if not schema_path.exists():
        schema_path.write_bytes(schema_bytes)
    schema_sha = sha256_file(schema_path)

    w = pd.read_csv(P / "campaign_data/windows.csv")
    clip_ids = w.clip_id.astype(str).to_numpy()
    y = w.target_h2.to_numpy().astype(np.int64)
    folds = w.fold.to_numpy().astype(np.int64)

    cohort = {
        "protocol_sha256": sha256_bytes(b"ds4-compliant-single-window-5fold-target_h2-nested-f1-v1"),
        "data_sha256": sha256_file(P / "campaign_data/windows.csv"),
        "split_sha256": sha256_bytes(folds.tobytes()),
        "evaluator_sha256": sha256_file(P / "scripts/48_compliant_ensemble.py"),
        "metric": "nested_cv_window_macro_f1",
        "direction": "maximize",
        "fidelity": "full_5fold",
        "aggregation_id": "mean_logit_across_seeds_v1",
    }

    # Recompute exact scores from saved OOF CSVs
    measured: dict[str, tuple[float, float, float, int, list[str]]] = {}

    # 1) Legacy 5-fold LoRAs (stored in campaign_data/windows.csv)
    for name, col in (("exp1", "z_exp1"), ("exp2b", "z_exp2b")):
        if col in w.columns:
            p = sigmoid_np(w[col].to_numpy(dtype=np.float64))
            f1_n = nested_cv_f1(y, p, folds)
            f1_05 = macro_f1(y, (p >= 0.5).astype(int))
            auc = float(roc_auc_score(y, p))
            measured[f"lora5:{name}"] = (f1_n, f1_05, auc, 1, ["campaign_data/windows.csv"])

    # 2) All completed compliant_results/ families
    fams: dict[str, list[tuple[np.ndarray, str]]] = {}
    for rj in sorted((P / "compliant_results").glob("*/result.json")):
        meta = json.loads(rj.read_text())
        if meta.get("partial"):
            continue
        d = rj.parent
        if not (d / "oof.csv").exists() or not (d / "test_probs.csv").exists():
            continue
        name = d.name
        base = name.rsplit("_s", 1)[0] if "_s" in name and name.rsplit("_s", 1)[1].isdigit() else name
        if base not in DESIGN_CATALOG:
            continue
        p = pd.read_csv(d / "oof.csv").set_index("clip_id").loc[clip_ids, "prob"].to_numpy(dtype=np.float64)
        fams.setdefault(base, []).append((logit_np(p), str((d / "oof.csv").relative_to(P))))

    for base, runs in sorted(fams.items()):
        p_agg = sigmoid_np(np.mean([r[0] for r in runs], axis=0))
        f1_n = nested_cv_f1(y, p_agg, folds)
        f1_05 = macro_f1(y, (p_agg >= 0.5).astype(int))
        auc = float(roc_auc_score(y, p_agg))
        measured[base] = (f1_n, f1_05, auc, len(runs), [r[1] for r in runs])

    def make_record(rec_id: str, status: str, **extra) -> dict:
        design, origin, rationale = DESIGN_CATALOG[rec_id]
        rec = {
            "schema_version": 1,
            "id": rec_id,
            "schema_id": DESCRIPTOR_SCHEMA["id"],
            "schema_sha256": schema_sha,
            "cohort": cohort,
            "design": design,
            "status": status,
            "origin": origin,
            "rationale": rationale,
        }
        rec.update(extra)
        return rec

    archive_records = []
    for rec_id, (f1_n, f1_05, auc, n_runs, refs) in sorted(measured.items()):
        archive_records.append(make_record(
            rec_id,
            status="complete",
            score=round(f1_n, 6),
            f1_at_05=round(f1_05, 6),
            auc=round(auc, 6),
            n_seeds=n_runs,
            evaluation_valid=True,
            score_verified=True,
            aggregation_complete=True,
            verification_passed=True,
            evidence_refs=refs,
        ))

    pending_ids = [pid for pid in ("vjg_jepa_h2_rect256", "vjg_jepa_h2_sq384") if pid not in measured]
    pending_records = [
        make_record(
            pid,
            status="running",
            score=None,
            evidence_refs=["scripts/49_vjepa_jepa_lora.py", "HANDOFF.md"],
        )
        for pid in pending_ids
    ]

    rtag = f"round-{a.round:03d}"
    archive_path = OUT_DIR / f"{rtag}-archive.json"
    pending_path = OUT_DIR / f"{rtag}-pending.json"
    ranking_path = OUT_DIR / f"{rtag}-ranking.json"
    archive_path.write_text(json.dumps(archive_records, indent=2) + "\n")
    pending_path.write_text(json.dumps(pending_records, indent=2) + "\n")

    if ranking_path.exists():
        ranking_path.unlink()
    subprocess.run([
        sys.executable, str(SKILL_SEARCH), "rank",
        "--schema", str(schema_path),
        "--archive", str(archive_path),
        "--records", str(archive_path),
        "--population-size", "32",
        "--neighbors", "5",
        "--output", str(ranking_path),
    ], check=True)

    rank_out = json.loads(ranking_path.read_text())
    by_id = {r["id"]: r for r in rank_out["ranked"]}
    print(f"\n=== Non-Dominated Research Pareto Audit ({rtag}, {len(archive_records)} completed 5-fold designs) ===")
    print(
        f"Schema: {DESCRIPTOR_SCHEMA['id']} ({schema_sha[:12]}) | "
        f"Incumbent: {rank_out['verified_incumbent_id']} ({rank_out['verified_incumbent_score']:.4f}) | "
        f"Fronts: {rank_out['summary']['front_count']}"
    )
    print(f"{'Front':>5s} {'ID':26s} {'Family':7s} {'F1_nest':>8s} {'AUC':>7s} {'Novelty':>8s} {'MinDist':>8s} {'Crowd':>8s} {'Seeds':>5s}")
    meta_by_id = {r["id"]: r for r in archive_records}
    for f_idx, front in enumerate(rank_out["fronts"]):
        rows = sorted(front, key=lambda rid: -by_id[rid]["objectives"][0])
        for rid in rows:
            rec = by_id[rid]
            m = meta_by_id[rid]
            cd = "BOUND" if rec["boundary"] else f"{rec['crowding_distance']:.4f}"
            md = rec["novelty_evidence"]["minimum_distance"]
            print(
                f"{f_idx:5d} {rid:26s} {m['design']['model_family']:7s} "
                f"{rec['objectives'][0]:8.4f} {m['auc']:7.4f} "
                f"{rec['objectives'][1]:8.4f} {md:8.4f} {cd:>8s} {m['n_seeds']:5d}"
            )

    if a.select:
        # Build grounded next-round proposals not yet measured
        prop_specs = [
            ("c9_tcn_mp30", ["c8_tcn_mp30"], "H-C9-TCN-MP30",
             "Mutate Front-0 incumbent (c8_tcn_mp30) to genuinely include 30 fps isolated mp30 stream (post mod_order fix)."),
            ("c9_tcn_mp30_causal_jepa", ["c8_tcn_mp30", "c8_tf_mp30_causal_jepa"], "H-C9-TCN-CJ",
             "Crossover of Front-0 TCN incumbent + causal/joint-JEPA recipe + real 30 fps mp30 stream."),
            ("c9_tcn_both", ["c8_tcn_mp30", "c7_both_base"], "H-C9-TCN-BOTH",
             "Crossover of Front-0 TCN incumbent + dual-aspect V-JEPA (sq384+rect) + real 30 fps mp30 stream."),
            ("c9_gru_mp30", ["c7_gru_base"], "H-C9-GRU-MP30",
             "Mutate BiGRU family with real 30 fps isolated mp30 stream (replacing pre-fix duplicate c8_gru_mp30)."),
        ]
        proposals = []
        for pid, parents, hid, rat in prop_specs:
            if pid in measured:
                continue
            valid_parents = [p for p in parents if p in by_id]
            proposals.append(make_record(
                pid,
                status="proposed",
                eligible=True,
                hypothesis_id=hid,
                rationale=rat,
                parents=valid_parents,
                evidence_refs=["HANDOFF.md", "scripts/mp30_win_feats.py", "scripts/46_compliant_win.py"],
                repetition=None,
            ))
        if proposals:
            prop_path = OUT_DIR / f"{rtag}-proposals.json"
            dist_path = OUT_DIR / f"{rtag}-distances.json"
            sel_path = OUT_DIR / f"{rtag}-selection.json"
            prop_path.write_text(json.dumps(proposals, indent=2) + "\n")
            for p in (dist_path, sel_path):
                if p.exists():
                    p.unlink()
            subprocess.run([
                sys.executable, str(SKILL_SEARCH), "distance",
                "--schema", str(schema_path),
                "--archive", str(archive_path),
                "--candidates", str(prop_path),
                "--pending", str(pending_path),
                "--neighbors", "5",
                "--output", str(dist_path),
            ], check=True)
            subprocess.run([
                sys.executable, str(SKILL_SEARCH), "select",
                "--schema", str(schema_path),
                "--archive", str(archive_path),
                "--candidates", str(prop_path),
                "--pending", str(pending_path),
                "--ranking", str(ranking_path),
                "--batch-size", str(a.batch_size),
                "--seed", "42",
                "--exploration-fraction", "0.25",
                "--neighbors", "5",
                "--output", str(sel_path),
            ], check=True)
            dist_out = json.loads(dist_path.read_text())
            sel_out = json.loads(sel_path.read_text())
            print(f"\n=== Candidate Pre-Training Novelty & Selection (batch={a.batch_size}) ===")
            for c in dist_out.get("candidates", []):
                ev = c.get("novelty_evidence", c)
                print(
                    f"  dist {c['id']:26s} min_d={ev['minimum_distance']:.4f} "
                    f"mean_k5={ev['novelty']:.4f} dups={ev.get('duplicates', [])}"
                )
            print("Selected batch:")
            for s in sel_out.get("selected", []):
                ev = s.get("distance_evidence", s.get("novelty_evidence", {}))
                md = ev.get("minimum_distance", float("nan"))
                nv = ev.get("novelty", float("nan"))
                print(
                    f"  -> [{s.get('lane', '?'):12s}] {s['id']:26s} "
                    f"parents={s.get('parents', [])} min_d={md:.4f} nov={nv:.4f}"
                )


if __name__ == "__main__":
    main()
