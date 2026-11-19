"""Generate campaign-input JSON (absolute paths on the faris execution host). Usage: make_config.py {main|smoke} OUT"""
import json
import sys

P = "/home/fariselhakim/Faris/projects/dataslayer-2026"
mode, out = sys.argv[1], sys.argv[2]
V2 = mode == "main2"  # continuation campaign ds4-seq-02: adds frozen V-JEPA 2 ViT-g embeddings, tolerant failure limit
if V2:
    mode = "main"
DATA = f"{P}/campaign_data2" if V2 else f"{P}/campaign_data"
EMBS = ("none", "small", "base", "large", "hplus") + (("vjg_sq384", "vjg_rect") if V2 else ())


def cat(*v, when=None):
    d = {"type": "categorical", "choices": list(v)}
    if when:
        d["when"] = when
    return d


def flt(lo, hi, log=False, when=None):
    d = {"type": "float", "low": lo, "high": hi, "log": log}
    if when:
        d["when"] = when
    return d


def it(lo, hi, when=None):
    d = {"type": "int", "low": lo, "high": hi}
    if when:
        d["when"] = when
    return d


H = {"decode": "hybrid"}
W = {"decode": "window"}
rule = {
    "name": "rule", "hypothesis": "H0: decode rules over earlier OOF logits; trivial/structural references",
    "parameters": {"source": cat("exp1", "exp2b", "exp2ares", "lora_mean", "all_mean"),
                   "decode": cat("zero", "after7", "window", "hybrid"),
                   "wthr": cat(0.3, 0.4, 0.5, 0.6, when=W), "agg_start": cat(5, 6, 7, 8, when=H),
                   "vthr": cat(-0.6, -0.3, 0.0, 0.3, 0.6, when=H), "onset": cat(6, 7, 8, when=H)},
    "anchors": [{"params": {"source": "exp1", "decode": "after7"}, "hypothesis": "H0 structural sec>=7 reference"},
                {"params": {"source": "lora_mean", "decode": "hybrid", "agg_start": 7, "vthr": 0.0, "onset": 7}, "hypothesis": "H0 lora mean fixed hybrid"},
                {"params": {"source": "exp2b", "decode": "hybrid", "agg_start": 7, "vthr": 0.0, "onset": 7}, "hypothesis": "H0 exp2b fixed hybrid"}],
    "resources": {"cpus": 1, "ram_mb": 1200, "disk_mb": 50, "timeout_seconds": 300},
}
stack = {
    "name": "stack", "hypothesis": "H5: per-window stacker over OOF logits + temporal neighbours + video aggregates + motion",
    "parameters": {"source": cat("exp1", "exp2b", "lora_mean", "all_mean"), "use_motion": cat(True, False), "use_video": cat(True, False),
                   "model": cat("logreg", "lgbm"), "C": flt(0.01, 10, True, when={"model": "logreg"}),
                   "n_estimators": it(100, 800, when={"model": "lgbm"}), "lr": flt(0.01, 0.2, True, when={"model": "lgbm"}),
                   "num_leaves": it(4, 32, when={"model": "lgbm"}), "min_child": it(10, 100, when={"model": "lgbm"}),
                   "decode": cat("window", "hybrid"), "wthr": cat(0.3, 0.4, 0.5, 0.6, when=W),
                   "agg_start": cat(6, 7, when=H), "vthr": cat(-0.3, 0.0, 0.3, when=H), "onset": cat(7, when=H)},
    "anchors": [{"params": {"source": "lora_mean", "use_motion": True, "use_video": True, "model": "logreg", "C": 0.3, "decode": "window", "wthr": 0.5},
                 "hypothesis": "H5 logreg reference"}],
    "resources": {"cpus": 1, "ram_mb": 1800, "disk_mb": 100, "timeout_seconds": 900},
}
seq_base = {"emb": "hplus", "logits": "lora_mean", "motion": False, "pos": "onehot", "arch": "bigru", "hidden": 64, "layers": 1,
            "dropout": 0.3, "input_dropout": 0.2, "lr": 0.001, "wd": 0.001, "target": "h2", "aux_video": 0.5, "aux_beh": 0.3,
            "crop_aug": True, "noise": 0.0, "decode": "window"}


def seqa(group, factor, control, **kw):
    return {"params": {**seq_base, **kw}, "hypothesis": f"H1/H3 anchor {group}:{factor}",
            "ablation": {"group": group, "factor": factor, "control": control}}


seq = {
    "name": "seq", "hypothesis": "H1-H3: cross-second sequence models over per-second embeddings/logits",
    "parameters": {"emb": cat(*EMBS), "logits": cat("none", "lora_mean", "all_mean"),
                   "motion": cat(True, False), "pos": cat("onehot", "scalar", "none"),
                   "arch": cat("bigru", "gru", "transformer", "tcn", "mlp"), "hidden": cat(32, 64, 128), "layers": cat(1, 2),
                   "dropout": flt(0.1, 0.5), "input_dropout": flt(0.0, 0.5), "lr": flt(0.0003, 0.003, True), "wd": flt(1e-5, 0.01, True),
                   "target": cat("h2", "h2_ls"), "aux_video": cat(0.0, 0.5), "aux_beh": cat(0.0, 0.3), "crop_aug": cat(True, False),
                   "noise": cat(0.0, 0.1, 0.3), "decode": cat("window", "hybrid")},
    "exclude": [{"emb": "none", "logits": "none"}],
    "anchors": [seqa("seq_arch", "mlp", True, arch="mlp"), seqa("seq_arch", "bigru", False),
                seqa("seq_arch", "transformer", False, arch="transformer"), seqa("seq_arch", "tcn", False, arch="tcn"),
                seqa("seq_emb", "base", True, emb="base"), seqa("seq_emb", "large", False, emb="large"),
                seqa("seq_emb", "none", False, emb="none"),
                seqa("seq_logits", "with_logits", True), seqa("seq_logits", "no_logits", False, logits="none")]
               + ([seqa("seq_emb_vjepa", "hplus", True), seqa("seq_emb_vjepa", "vjg_sq384", False, emb="vjg_sq384"),
                   seqa("seq_emb_vjepa", "vjg_rect", False, emb="vjg_rect"),
                   seqa("seq_emb_vjepa_tf", "vjg_sq384_transformer", False, emb="vjg_sq384", arch="transformer", decode="hybrid")]
                  if V2 else []),
    "fidelity": {"max_steps": 60 if mode == "main" else 8, "min_steps": 10 if mode == "main" else 2, "reduction_factor": 3},
    "resources": {"cpus": 1, "ram_mb": 1800, "disk_mb": 200, "timeout_seconds": 1800},
}
L = "vit_huge_plus_patch16_dinov3.lvd1689m"
lora_base = {"backbone": L, "head": "attn_pool", "target": "video_sec6", "epochs": 3, "lora_k": 8, "lora_lr": 6e-5, "num_frames": 8,
             "aux_weight": 0.5, "train_stride": 30, "batch_size": 8, "decode": "hybrid"}
lora = {
    "name": "lora", "hypothesis": "H4: LoRA DINOv3 window classifier trained with onset-aware targets",
    "parameters": {"backbone": cat(L, "vit_large_patch16_dinov3.lvd1689m"), "head": cat("mean", "attn_pool"),
                   "target": cat("video_sec6", "h2_all", "h2_sec4"), "epochs": cat(3, 4), "lora_k": cat(8, 12),
                   "lora_lr": cat(4e-5, 6e-5, 1e-4), "num_frames": cat(8), "aux_weight": cat(0.0, 0.5), "train_stride": cat(30),
                   "batch_size": cat(8), "decode": cat("hybrid", "window")},
    "anchors": [{"params": lora_base, "hypothesis": "H4 control: exp2b-like recipe, final epoch",
                 "ablation": {"group": "lora_target", "factor": "video_sec6", "control": True}},
                {"params": {**lora_base, "target": "h2_all"}, "hypothesis": "H4 onset-aware target, all seconds",
                 "ablation": {"group": "lora_target", "factor": "h2_all", "control": False}},
                {"params": {**lora_base, "target": "h2_sec4"}, "hypothesis": "H4 onset-aware target, sec>=4",
                 "ablation": {"group": "lora_target", "factor": "h2_sec4", "control": False}}],
    "resources": {"cpus": 3, "ram_mb": 4600, "disk_mb": 3000, "gpus": 1, "vram_mb": 40000, "timeout_seconds": 14400},
}
pil_seq = {**seq_base, "logits": "none", "aux_beh": 0.0}
E = f"{P}/campaign_prep/evidence"
cfg = {
    "version": 1, "id": ("ds4-seq-02" if V2 else "ds4-seq-01") if mode == "main" else "ds4-smoketest-01",
    "competition_root": P, "adapter": "adapter.py",
    "metric": "macro_f1_target_h2", "direction": "maximize",
    "inputs": {"data": DATA} | ({"folds": f"{P}/artifacts/folds.csv", "frames": f"{P}/data_frames"} if mode == "main" else {}),
    "brief": {"description": "Data Slayer 4.0 exam-cheating per-second classification; development OOF campaign (no test predictions).",
              "rules": f"{E}/rules.md", "compute_access": "faris A100 node (JupyterHub bridge via `compute a100`), 4 vCPU / 16 GiB cgroup, 1x A100-80GB",
              "external_data_policy": "banned (competition rule 8); only competition train data",
              "pretrained_policy": ("cached DINOv3 timm weights + frozen V-JEPA 2 ViT-g (facebook/vjepa2-vitg-fpc64-384) embeddings (pretrained tools allowed by rule 2); HF_HUB_OFFLINE=1"
                                    if V2 else "cached DINOv3 timm weights only (tools allowed by rule 2); HF_HUB_OFFLINE=1")},
    "evidence": {"research": f"{E}/research.md", "eda": f"{E}/eda.md", "hypotheses": f"{E}/hypotheses.md",
                 "applicability": f"{E}/applicability.md", "validation_contract": f"{P}/campaign_prep/validation/validation_contract.json"},
    "protocols": {"screen": {"split": f"{DATA}/split_screen.json"}, "confirm": {"split": f"{DATA}/split_screen.json"}},
    "families": [rule, stack, seq] + ([lora] if mode == "main" else []),
    "budget_seconds": int(sys.argv[3]) if len(sys.argv) > 3 else (55800 if mode == "main" else 600),
    "storage_limit_mb": 20000 if mode == "main" else 2000,
    "max_trials": 4000, "max_workers": 2, "seeds": [11, 22, 33], "confirmation_seeds": [44, 55], "confirmation_top_k": 3,
    "reserve_fraction": 0.1, "breadth_fraction": 0.4, "cpu_limit": 4, "search_seed": 43 if V2 else 42, "family_failure_limit": 25 if V2 else 3,
    "orphan_timeout_seconds": 300,
    "family_share": {"rule": 0.03, "stack": 0.12, "seq": 0.85, "lora": 1.0},
    "validation_gate": {"function": "gate_checks", "reference_pilot": "rule_hybrid_exp1", "pilots": [
        {"id": "rule_zero", "family": "rule", "params": {"source": "exp1", "decode": "zero"}, "seed": 11},
        {"id": "rule_hybrid_exp1", "family": "rule", "params": {"source": "exp1", "decode": "hybrid", "agg_start": 7, "vthr": 0.0, "onset": 7}, "seed": 11},
        {"id": "seq_pilot_s11", "family": "seq", "params": pil_seq, "seed": 11},
        {"id": "seq_pilot_s22", "family": "seq", "params": pil_seq, "seed": 22},
        {"id": "seq_canary", "family": "seq", "params": {**pil_seq, "canary": True}, "seed": 11}]},
}
json.dump(cfg, open(out, "w"), indent=2)
print("wrote", out, "families", [f["name"] for f in cfg["families"]])
