#!/usr/bin/env bash
# Chain 2 (replaces the tail of run_full_autonomous.py so everything fits before 06:00 WIB / 23:00 UTC).
# Usage: bash scripts/run_chain2.sh <EXP1_PID> <ORCH_PID>
# The orchestrator must already be SIGSTOPped so it cannot launch its own Exp2B/Exp3.
set -u
EXP1_PID=$1
ORCH_PID=$2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
PY=.venv/bin/python

echo "[CHAIN2] $(date -u) waiting for Exp1 pid=$EXP1_PID"
while true; do
  st=$(ps -o stat= -p "$EXP1_PID" 2>/dev/null | tr -d ' ')
  if [ -z "$st" ] || [[ "$st" == Z* ]]; then break; fi
  sleep 30
done
kill -9 "$ORCH_PID" 2>/dev/null || true
echo "[CHAIN2] $(date -u) Exp1 finished; orchestrator killed"

# Stage 1 ensemble (exp1 + frozen models) as a guaranteed fallback
$PY -u src/exp4_ensemble.py && {
  cp submissions/sub_final_ensemble.csv submissions/sub_stage1_ensemble.csv
  cp submissions/sub_final_ensemble_calibrated.csv submissions/sub_stage1_ensemble_calibrated.csv
  cp artifacts/results/final_leaderboard.csv artifacts/results/stage1_leaderboard.csv
}
touch artifacts/STAGE1_DONE

# Exp2B-lite: ViT-H+ LoRA + attn_pool head, 3 epochs (~21 min/fold)
$PY -u src/exp1_dinov3_lora.py \
  --tag exp2b_dinov3_lora_temporal \
  --model-name vit_huge_plus_patch16_dinov3.lvd1689m \
  --lora-last-k 8 --head-type attn_pool \
  --epochs 3 --batch-size 8 --lora-lr 6e-5 --head-lr 3e-4 \
  --seed 43 --folds 0 1 2 3 4
echo "[CHAIN2] $(date -u) Exp2B exit=$?"

$PY -u src/exp4_ensemble.py
echo "[CHAIN2] $(date -u) final ensemble exit=$?"
touch artifacts/CHAIN2_DONE
