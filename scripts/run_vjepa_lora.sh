#!/usr/bin/env bash
# Waits for the frozen V-JEPA extraction to finish (GPU free of it), then smoke-tests and runs the ViT-g LoRA 5-fold.
set -euo pipefail
cd /home/fariselhakim/Faris/projects/dataslayer-2026
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=.venv/bin/python
while [ ! -f vjepa_data/extract_log.json ]; do sleep 60; done
$PY -u scripts/17_vjepa_lora.py vjg_lora_smoke --smoke --epochs 1
$PY -u scripts/17_vjepa_lora.py vjg_lora_v1 --epochs 2 --frames 16 --hw 256 448 --k 8 --bs 8
echo VJG_LORA_DONE
