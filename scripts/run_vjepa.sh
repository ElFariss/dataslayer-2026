#!/usr/bin/env bash
# V-JEPA 2 ViT-g chain: frozen extraction (GPU) -> data prep + linear probe -> 2-shard seq sweep (CPU). Outside the campaign.
set -euo pipefail
cd /home/fariselhakim/Faris/projects/dataslayer-2026
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=.venv/bin/python
[ -f vjepa_data/extract_log.json ] || $PY -u scripts/14_vjepa_extract.py
$PY -u scripts/16_vjepa_prep.py
$PY -u scripts/15_vjepa_seq_sweep.py 0 2 > vjepa_data/sweep0.log 2>&1 &
$PY -u scripts/15_vjepa_seq_sweep.py 1 2 > vjepa_data/sweep1.log 2>&1 &
wait
touch vjepa_data/VJEPA_DONE
echo VJEPA_DONE
