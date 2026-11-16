"""Autonomous campaign orchestrator that runs on faris A100 after laptop shuts down."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.metrics import compute_binary_metrics


PY = ".venv/bin/python"
ENV = {
    **os.environ,
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "HF_HUB_OFFLINE": "1",
}


def pid_alive(pid: int) -> bool:
    return Path(f"/proc/{pid}").exists()


def eval_oof_csv(path: Path) -> dict | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    act = df[df["sec_idx"] >= 7]
    return compute_binary_metrics(act["label"].to_numpy(), act["prob"].to_numpy(), threshold=0.5)


def run_cmd(cmd: list[str], name: str) -> int:
    print(f"\n[ORCH] >>> Starting {name}: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, env=ENV, check=False)
    print(f"[ORCH] <<< Finished {name} exit={proc.returncode} ({time.time() - t0:.1f}s)", flush=True)
    return proc.returncode


def main() -> None:
    f0_pid = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    if f0_pid > 0:
        print(f"[ORCH] Waiting for exp_f0_suite pid={f0_pid} to finish...", flush=True)
        while pid_alive(f0_pid):
            time.sleep(30)
        print(f"[ORCH] exp_f0_suite pid={f0_pid} finished!", flush=True)

    # 1. Pick best DINOv3 LoRA config from Fold 0 ablations
    lora_candidates = [
        ("f0_vitl_lora_k6", "vit_large_patch16_dinov3.lvd1689m", "6", "16", "8e-5"),
        ("f0_vitl_lora_k12", "vit_large_patch16_dinov3.lvd1689m", "12", "16", "8e-5"),
        ("f0_vithp_lora_k8", "vit_huge_plus_patch16_dinov3.lvd1689m", "8", "8", "6e-5"),
    ]
    best_lora = lora_candidates[1]  # fallback vitl_k12
    best_auc = -1.0
    print("\n[ORCH] Fold 0 DINOv3 LoRA comparison:", flush=True)
    for tag, mname, lk, bs, lr in lora_candidates:
        m = eval_oof_csv(Path(f"artifacts/results/{tag}_oof.csv"))
        if m is not None:
            print(f"  {tag:20s}: ActAUC={m['roc_auc']:.4f} ActAcc={m['accuracy']:.4f} Loss={m['log_loss']:.4f}", flush=True)
            if m["roc_auc"] > best_auc:
                best_auc = m["roc_auc"]
                best_lora = (tag, mname, lk, bs, lr)
    _, win_model, win_k, win_bs, win_lr = best_lora
    print(f"[ORCH] Selected Exp1 DINOv3 LoRA config: model={win_model}, last_k={win_k}, bs={win_bs}, lr={win_lr}", flush=True)

    # Run Full 5-Fold Experiment 1: DINOv3 LoRA (MeanPool)
    run_cmd([
        PY, "-u", "src/exp1_dinov3_lora.py",
        "--tag", "exp1_dinov3_lora",
        "--model-name", win_model,
        "--lora-last-k", win_k,
        "--head-type", "mean",
        "--epochs", "6",
        "--batch-size", win_bs,
        "--lora-lr", win_lr,
        "--head-lr", "3e-4",
        "--folds", "0", "1", "2", "3", "4",
    ], "Exp1_DINOv3_LoRA_5Fold")

    # 2. Pick best Temporal Head from exp2a_residual.csv / exp2a_frozen_temporal.csv
    win_head = "res_bigru"
    head_candidates = []
    for csv_p in [Path("artifacts/results/exp2a_residual.csv"), Path("artifacts/results/exp2a_frozen_temporal.csv")]:
        if csv_p.exists():
            df = pd.read_csv(csv_p)
            for r in df[df["head"] != "mean"].itertuples():
                head_candidates.append((float(r.act_auc), str(r.head), str(r.backbone)))
    if head_candidates:
        head_candidates.sort(reverse=True)
        print("\n[ORCH] Top Frozen Temporal Heads:", head_candidates[:4], flush=True)
        win_head = head_candidates[0][1]
    print(f"[ORCH] Selected Exp2B Temporal Head: {win_head}", flush=True)

    # Run Full 5-Fold Experiment 2B: End-to-End DINOv3 LoRA + Winning Temporal Head
    run_cmd([
        PY, "-u", "src/exp1_dinov3_lora.py",
        "--tag", "exp2b_dinov3_lora_temporal",
        "--model-name", win_model,
        "--lora-last-k", win_k,
        "--head-type", win_head,
        "--epochs", "6",
        "--batch-size", win_bs,
        "--lora-lr", win_lr,
        "--head-lr", "3e-4",
        "--folds", "0", "1", "2", "3", "4",
    ], "Exp2B_DINOv3_LoRA_Temporal_5Fold")

    # 3. Pick best V-JEPA 2 mode from Fold 0 checks
    vj_candidates = [
        ("f0_vjepa2_pooler", "pooler_only", "16", "0", "3e-4"),
        ("f0_vjepa2_lora_k8", "lora", "12", "8", "2e-4"),
    ]
    best_vj = vj_candidates[1]
    best_vj_auc = -1.0
    print("\n[ORCH] Fold 0 V-JEPA 2 comparison:", flush=True)
    for tag, mode, bs, lk, hlr in vj_candidates:
        m = eval_oof_csv(Path(f"artifacts/results/{tag}_oof.csv"))
        if m is not None:
            print(f"  {tag:20s}: ActAUC={m['roc_auc']:.4f} ActAcc={m['accuracy']:.4f} Loss={m['log_loss']:.4f}", flush=True)
            if m["roc_auc"] > best_vj_auc:
                best_vj_auc = m["roc_auc"]
                best_vj = (tag, mode, bs, lk, hlr)
    _, vj_mode, vj_bs, vj_lk, vj_hlr = best_vj
    print(f"[ORCH] Selected Exp3 V-JEPA 2 config: mode={vj_mode}, last_k={vj_lk}, bs={vj_bs}", flush=True)

    # Run Full 5-Fold Experiment 3: V-JEPA 2
    run_cmd([
        PY, "-u", "src/exp3_vjepa2.py",
        "--tag", "exp3_vjepa2",
        "--mode", vj_mode,
        "--lora-last-k", vj_lk,
        "--epochs", "6",
        "--batch-size", vj_bs,
        "--lora-lr", "8e-5",
        "--head-lr", vj_hlr,
        "--folds", "0", "1", "2", "3", "4",
    ], "Exp3_VJEPA2_5Fold")

    # 4. Run Final Ensemble & Verification
    run_cmd([PY, "-u", "src/exp4_ensemble.py"], "Exp4_Ensemble_Verify")

    summary = {
        "exp1_config": {"model": win_model, "lora_last_k": win_k, "head": "mean"},
        "exp2b_config": {"model": win_model, "lora_last_k": win_k, "head": win_head},
        "exp3_config": {"mode": vj_mode, "lora_last_k": vj_lk},
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
    }
    Path("artifacts/CAMPAIGN_DONE.json").write_text(json.dumps(summary, indent=2))
    print("\n=== AUTONOMOUS CAMPAIGN COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
