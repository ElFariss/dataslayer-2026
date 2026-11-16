#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1

echo "=== Step 1: Experiment 2A Residual Temporal Heads (Full 5-fold CV on cached features) ==="
.venv/bin/python -u src/exp2_temporal_heads.py --heads mean res_bigru res_attn --tag exp2a_residual

echo "=== Step 2: Experiment 1 Fold 0 Ablation — DINOv3 ViT-Large LoRA last_k=6 ==="
.venv/bin/python -u src/exp1_dinov3_lora.py --tag f0_vitl_lora_k6 --model-name vit_large_patch16_dinov3.lvd1689m --lora-last-k 6 --epochs 6 --batch-size 16 --lora-lr 8e-5 --head-lr 3e-4 --folds 0

echo "=== Step 3: Experiment 1 Fold 0 Ablation — DINOv3 ViT-Large LoRA last_k=12 ==="
.venv/bin/python -u src/exp1_dinov3_lora.py --tag f0_vitl_lora_k12 --model-name vit_large_patch16_dinov3.lvd1689m --lora-last-k 12 --epochs 6 --batch-size 16 --lora-lr 8e-5 --head-lr 3e-4 --folds 0

echo "=== Step 4: Experiment 1 Fold 0 Ablation — DINOv3 ViT-Huge+ LoRA last_k=8 ==="
.venv/bin/python -u src/exp1_dinov3_lora.py --tag f0_vithp_lora_k8 --model-name vit_huge_plus_patch16_dinov3.lvd1689m --lora-last-k 8 --epochs 6 --batch-size 8 --lora-lr 6e-5 --head-lr 3e-4 --folds 0

echo "=== Step 5: Experiment 3 Fold 0 Check — V-JEPA 2 pooler_only ==="
.venv/bin/python -u src/exp3_vjepa2.py --tag f0_vjepa2_pooler --mode pooler_only --epochs 6 --batch-size 16 --head-lr 3e-4 --folds 0

echo "=== Step 6: Experiment 3 Fold 0 Check — V-JEPA 2 LoRA last_k=8 ==="
.venv/bin/python -u src/exp3_vjepa2.py --tag f0_vjepa2_lora_k8 --mode lora --lora-last-k 8 --epochs 6 --batch-size 12 --lora-lr 8e-5 --head-lr 2e-4 --folds 0

echo "=== FOLD 0 SUITE DONE ==="
