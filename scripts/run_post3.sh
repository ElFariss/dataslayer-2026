#!/usr/bin/env bash
# Watcher: runs video-level post-processing (scripts/08_video_postprocess.py) as chain2 stages finish.
set -u
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
PY=.venv/bin/python
R=artifacts/results
post() { $PY -u scripts/08_video_postprocess.py "$1" "$2" "$3" 2>&1 | grep -v -i warning; }

while [ ! -f artifacts/STAGE1_DONE ]; do sleep 60; done
echo "[POST3] $(date -u) stage1"
post exp1 $R/exp1_dinov3_lora_oof.csv $R/exp1_dinov3_lora_test_probs.npy
cp $R/exp4_ensemble_oof.csv $R/stage1_ensemble_oof.csv && cp $R/exp4_ensemble_test_probs.npy $R/stage1_ensemble_test_probs.npy
post ens1 $R/stage1_ensemble_oof.csv $R/stage1_ensemble_test_probs.npy
touch artifacts/POST_STAGE1_DONE

while [ ! -f artifacts/CHAIN2_DONE ]; do sleep 60; done
echo "[POST3] $(date -u) stage2"
post exp2b $R/exp2b_dinov3_lora_temporal_oof.csv $R/exp2b_dinov3_lora_temporal_test_probs.npy
post ens2 $R/exp4_ensemble_oof.csv $R/exp4_ensemble_test_probs.npy
touch artifacts/POST_STAGE2_DONE
echo "[POST3] $(date -u) done"
