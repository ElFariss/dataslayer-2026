# Data Slayer 4.0 — Project Handoff

## 1. Objective & Dataset Findings
- **Task**: Binary exam-cheating video classification (`0 = normal`, `1 = cheat`) for Kaggle competition `data-slayer-4`.
  - **Normal (4 behaviors × 2 angles Front/Side)**: `Checking_Smartwatch`, `Looking_Around`, `Thinking`, `Writing_Answers`.
  - **Cheat (4 behaviors × 2 angles Front/Side)**: `Looking_Under_the_Desk`, `Reading_Hidden_Notes`, `Repeated_Peeking`, `Using_Smartwatch`.
- **Train set**: `416` `.MOV` videos (`26` subjects × `16` videos, `1280×720` HEVC @ ~30 FPS, `13.57s–18.62s` = `407–558` frames, total `199,957` frames).
- **Test set**: `1,515` `test_seq_*` folders (`test_seq_00001`..`test_seq_01515`), **30 frames (`1.0s`) each**, stored as **`640×360` JPEGs** (not `1280×720`).
- **Key EDA Findings**:
  1. **Resolution match**: Train videos were pre-extracted once on `faris` as `640×360` JPEGs (`data_frames/train/...`) to match test resolution and eliminate on-the-fly HEVC decode overhead.
  2. **Intro baseline vs active window**: Across 25/26 training subjects, seconds `0..6` are primarily neutral sitting/writing (`p25` motion `0.146–0.171`), with the labeled action starting around **second 7** (`sec 7` `p25` jumps to `0.366`, mean `0.494`), matching the test sequence motion distribution (`mean=0.474`, `median=0.508`, `p25=0.299`). Training on `sec6_all` (`sec >= 6`) consistently beat unfiltered training (`all`) across every backbone on both Active (`sec >= 7`) and full-video (`All`) OOF metrics.
  3. **Aspect ratio**: DINOv3's 2D RoPE natively supports `256×448` (16:9), beating square `224×224` by `+6.1%` Active ROC-AUC on `vit_base` (`0.6687 → 0.7295`) by preserving hands/desk edges in `front` and `side` views.
  4. **Validation split**: Strict 5-fold subject-level `GroupKFold` (`artifacts/folds.csv`, 26 subjects split 6/5/5/5/5) evaluated on non-overlapping 30-frame (`1s`) windows.

## 2. Compute & Environment Notes (`faris` A100)
- **Host**: `faris` (`node480`), `NVIDIA A100-SXM4-80GB`, remote project path `/home/fariselhakim/Faris/projects/dataslayer-2026`.
- **Container cgroup limits** (critical for stability):
  - **4 vCPUs** (`400000 100000` in `/sys/fs/cgroup/cpu.max`): PyTorch defaults to `128` OpenMP threads without `OMP_NUM_THREADS=1`, which caused severe futex thrashing. Fixed via `src/runtime_env.py`.
  - **16 GiB RAM** (`17179869184` in `/sys/fs/cgroup/memory.max`): keep `num_workers=2` and avoid holding large decoded tensors in CPU RAM.
  - **1.0 GiB `/dev/shm`**: `exp3_vjepa2.py` hit `No space left on device (28)` with `batch_size*2=32` on 16-frame clips in `exp_f0_suite`. Fixed in `src/runtime_env.py` (`set_sharing_strategy("file_system")`) and `src/exp3_vjepa2.py` (`va_loader`/`test_loader` `batch_size=args.batch_size`) and synced to `faris`.
- **Cached Assets on `faris`**:
  - Competition files: `~/.cache/kagglehub/competitions/data-slayer-4`
  - Pre-extracted `640×360` train frames: `data_frames/train/` (`199,957` JPEGs)
  - Cached DINOv3 per-frame embeddings: `artifacts/features/*.pt`
  - Pretrained weights in `~/.cache/huggingface/hub/`:
    - `timm`: `vit_small_patch16_dinov3.lvd1689m`, `vit_base_patch16_dinov3.lvd1689m`, `vit_large_patch16_dinov3.lvd1689m`, `vit_huge_plus_patch16_dinov3.lvd1689m`
    - HF `facebook/dinov3-vitb16-pretrain-lvd1689m`, `facebook/dinov3-convnext-small-pretrain-lvd1689m`
    - HF `facebook/vjepa2-vitl-fpc16-256-ssv2`, `facebook/vjepa2-vitl-fpc64-256`

## 3. Observed Results So Far

### Exp 0 — Frozen DINOv3 Backbone & Resolution Benchmark (5-Fold Subject CV, `cls_patch`, `sec6_all`)
| Backbone | Params | Resolution | Active Acc | Active F1 | Active ROC-AUC | Active LogLoss | Video Acc | Video AUC |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `vit_small` | 21.6M | `256×448` | `0.6219` | `0.6219` | `0.6667` | `0.6462` | `0.6274` | `0.6849` |
| `vit_base` | 85.6M | `224×224` | `0.6165` | `0.6148` | `0.6687` | `0.6497` | `0.6250` | `0.6881` |
| `vit_base` | 85.6M | `256×448` | `0.6546` | `0.6538` | `0.7295` | `0.6037` | `0.6755` | `0.7556` |
| `vit_large` | 303.1M | `256×448` | `0.6741` | `0.6736` | `0.7513` | `0.5792` | `0.7163` | `0.7867` |
| `vit_huge_plus` | 840.5M | `256×448` | `0.6648` | `0.6643` | **`0.7584`** | **`0.5734`** | `0.7163` | **`0.7967`** |

*(With `LayerNorm` in `exp2a_residual.csv`, `vit_huge_plus` `mean` reached `ActAcc=0.6840`, `ActAUC=0.7612`, `ActLoss=0.5731`, `VidAcc=0.7260`.)*

### Exp 2A — Frozen Temporal Heads (5-Fold Subject CV)
- Best frozen temporal head by Active ROC-AUC: `vit_huge_plus` + `attn_pool` (`ActAcc=0.6685`, `ActAUC=0.7417`, `ActLoss=0.6119`), and `vit_large` + `transformer` (`ActAcc=0.6730`, `ActAUC=0.7239`).
- Temporal heads strongly improved **`Repeated_Peeking`** (e.g., `vit_huge_plus` `mean` `0.3868` → `transformer` `0.6044`), though heavier standalone MLPs increased LogLoss on frozen features.

### Exp 1 Fold 0 Ablation — DINOv3 LoRA Layer Depth & Backbone (`sec6_all`, `256×448`, `head=mean`)
| Run | Blocks Tuned | Active Acc | Active ROC-AUC | Active LogLoss | Video Acc | Video AUC |
|---|---|---:|---:|---:|---:|---:|
| `f0_vitl_lora_k6` (`vit_large`) | last 6 / 24 | `0.7099` | `0.8270` | `0.5359` | `0.7396` | `0.8676` |
| `f0_vitl_lora_k12` (`vit_large`) | last 12 / 24 | `0.7469` | `0.8331` | `0.5084` | `0.7917` | `0.8780` |
| **`f0_vithp_lora_k8` (`vit_huge_plus`)** | **last 8 / 32** | **`0.7975`** | **`0.8887`** | **`0.4158`** | **`0.8854`** | **`0.9392`** |

## 4. Currently Running Autonomous Campaign (`faris`)
`full_autonomous` (`scripts/run_full_autonomous.py`, log `~/.a100-jobs/full_autonomous/job.log`) is running detached on `faris` (`node480`) and is currently executing:
1. **`Exp1_DINOv3_LoRA_5Fold`** (`vit_huge_plus_patch16_dinov3.lvd1689m`, `lora_last_k=8`, `head=mean`, `bs=8`, `lora_lr=6e-5`, 5 folds) → `submissions/sub_exp1_dinov3_lora.csv`
2. **`Exp2B_DINOv3_LoRA_Temporal_5Fold`** (`vit_huge_plus`, `lora_last_k=8`, `head=attn_pool`, 5 folds) → `submissions/sub_exp2b_dinov3_lora_temporal.csv`
3. **`Exp3_VJEPA2_5Fold`** (`facebook/vjepa2-vitl-fpc16-256-ssv2`, `mode=lora`, `lora_last_k=8`, `bs=12`, 5 folds) → `submissions/sub_exp3_vjepa2.csv`
4. **`Exp4_Ensemble_Verify`** (`src/exp4_ensemble.py`) → nested OOF logit blend, threshold calibration, `artifacts/results/final_leaderboard.csv`, `submissions/sub_final_ensemble.csv`, `submissions/sub_final_ensemble_calibrated.csv`, and `artifacts/CAMPAIGN_DONE.json`.

## 5. Resume / Check Commands
```bash
# Check status and logs on faris
compute a100 poll full_autonomous --node faris --project dataslayer-2026
compute a100 log full_autonomous --node faris --project dataslayer-2026 --tail 80

# Once artifacts/CAMPAIGN_DONE.json exists, sync all results & submissions locally
compute a100 sync pull --node faris --project dataslayer-2026 artifacts/results /home/parasite/Project/Competition/dataslayer-2026/artifacts/results
compute a100 sync pull --node faris --project dataslayer-2026 submissions /home/parasite/Project/Competition/dataslayer-2026/submissions

# Re-run ensemble & submission check alone if needed
compute a100 bg --node faris --project dataslayer-2026 --job exp4_ens -- 'OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 .venv/bin/python -u src/exp4_ensemble.py'
```

## 6. Repository Layout
- `src/`: `runtime_env.py`, `folds.py`, `dataset.py`, `metrics.py`, `heads.py`, `exp0_benchmark_dinov3.py`, `exp1_dinov3_lora.py`, `exp2_temporal_heads.py`, `exp3_vjepa2.py`, `exp4_ensemble.py`
- `scripts/`: `00_probe_shapes.py`, `01_download_and_check.py`, `01b_check_models.py`, `02_eda.py`, `03_extract_frames_and_inspect.py`, `run_fold0_suite.sh`, `run_full_autonomous.py`
- `artifacts/`: `train_frames_index.csv`, `results/*.csv`
- `submissions/`: `sub_exp0_dinov3_baseline.csv`, `sub_exp2a_dinov3_temporal.csv`, `sub_exp2a_residual.csv` (plus `sub_exp1_*`, `sub_exp2b_*`, `sub_exp3_*`, `sub_final_ensemble*.csv` upon completion)
