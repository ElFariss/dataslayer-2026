#!/usr/bin/env bash
# L40 server (gpu-labkc, shared): V-JEPA 2 ViT-g LoRA, 3-fold, native-aspect 352x624, seed 22, on GPU 1.
# Private local work dir (mode 700) for data/frames/weights/outputs; logs + copies of results on the NAS home.
# Expects the Kaggle token in $R/.tok (mode 600); it is read into the environment and deleted immediately, and the
# runner deletes kagglehub's token file right after the download.
set -euo pipefail
W=$HOME/faris/projects/dataslayer-2026
R=/tmp/ds4-faris
mkdir -p "$W" "$R"
chmod 700 "$R"
cd "$W"
TOKFILE="$R/.tok"
export KAGGLE_API_TOKEN="$(cat "$TOKFILE")"
rm -f "$TOKFILE"
if [ ! -x "$R/.venv/bin/python" ]; then
  python3 -m venv "$R/.venv"
  "$R/.venv/bin/pip" install -q --upgrade pip
  "$R/.venv/bin/pip" install -q torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu126
  "$R/.venv/bin/pip" install -q pandas==3.1.1 numpy==2.4.6 huggingface-hub==2.4.0
fi
export DS4_ROOT="$R/ds4" DS4_DELETE_TOKEN=1 DS4_TAG=vjg_lora3_rect_s22 CUDA_VISIBLE_DEVICES=1 \
       KAGGLEHUB_CACHE="$R/kagglehub" HF_HOME="$R/hf" PYTHONUNBUFFERED=1
"$R/.venv/bin/python" -u colab_lora_job.py vjepa --hw 352 624 --seed 22 2>&1 | tee -a "$W/l40_vjepa_rect.log"
mkdir -p "$W/results" && cp -r "$R/ds4/vjepa_runs/vjg_lora3_rect_s22" "$W/results/" 2>/dev/null || true
echo "L40_JOB_FINISHED $(date -Is)" | tee -a "$W/l40_vjepa_rect.log"
