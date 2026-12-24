# Data Slayer 4.0 — Edge Distillation Suite (`edge_distill/`)

Distills the **Data Slayer 4.0** competition ensemble (**37-run V-JEPA 2 ViT-H/ViT-L + ViT-g + ViTPose + TCN/BiGRU + LGBM**, `0.9031` Public LB, 5-fold OOF `Rule F1 = 0.8765`, `Vis F1 = 0.9057`, `Vis AUC = 0.9795`) into ultra-small, low-latency, low-power edge models across **two complementary deployment tiers**:

- **Tier 1 (Ultra-Micro Pose-Only / Bare-Metal C99, `0.69 KB – 29 KB` INT8):** Zero-dependency C99 headers (`exported_c99/*.h`, verified at `0.000000` max abs diff vs PyTorch), `0.17 – 42 μs/clip` and `3.5 – 892 μJ/clip` on Intel RAPL, up to `0.7626` Vis F1 (`0.8667` Vis AUC).
- **Tier 2 (Sparse-RGB & 3D Video Mobile Backbones, `0.71 MB – 27 MB` INT8 / `0.39 MB – 13.8 MB` INT4):** Distilled directly from the 37-run teacher's 9-class soft targets (`artifacts/teacher_9class_targets.npz`), reaching **0.8767 Vis F1** for INT8 Video Swin3D-T (27.0 MB) and **0.8697** for INT4 (13.8 MB), **`0.85+` Vis F1** for pure-2D **`3.3–4.8 MB` INT8** `ConvNeXt-Atto/Femto` (zero custom shift ops), and **`0.8809` Vis F1 / `0.9687` Vis AUC** for compact **`20 MB` INT4** edge ensembles (~700× smaller than the teacher).

See **[EDGE_DISTILLATION_REPORT.md](EDGE_DISTILLATION_REPORT.md)** for the full results, Pareto figures (`figures/`), hardware power/latency/size matrix, and error analysis.

---

## Directory Structure

```text
edge_distill/
├── EDGE_DISTILLATION_REPORT.md        # Full scientific report, tables & findings
├── README.md                          # This handoff & reproduction guide
├── artifacts/
│   ├── teacher_9class_targets.npz     # 191 KB exact 37-run teacher OOF/test soft targets + folds + labels
│   └── teacher_reference.json         # Verified teacher OOF/LB metrics & agreement
├── figures/
│   ├── fig1_unified_pareto_size_latency_energy.png
│   ├── fig2_distillation_and_ablations.png
│   ├── fig3_quantization_and_runtime.png
│   └── fig4_per_behavior_and_e2e_system.png
├── exported_c99/                      # 19 bit-exact zero-dependency C99 INT8/GBDT headers (diff = 0.0)
│   ├── D_NanoHybrid_c24_h32_p48_10fps_KD.h
│   ├── D_NanoHybrid_c16_h24_p48_6fps_KD.h
│   ├── D_NanoDSTCN_c8_d1_p26_6fps_KD.h
│   ├── D_GBDT_100t_d4_p48_10fps_KD.h
│   └── ...
├── results/
│   ├── unified_pareto_table.csv       # Unified Teacher + Tier-2 + Tier-1 (size, latency, energy, F1)
│   ├── all_ablations.csv              # All 91 Tier-1 5-fold pose-only ablations
│   ├── quantization_ladder.csv        # Tier-1 FP32 -> FP16 -> INT8/INT4 PTQ & QAT ladder
│   ├── hardware_benchmark.csv         # Real Intel Core i5-12450H RAPL + C99 latency measurements
│   ├── rapl_hardware_meta.json        # Intel RAPL idle baselines & CPU metadata
│   ├── ablation_summary.json          # Tier-1 per-behavior errors & channel pruning metadata
│   └── rgb/
│       ├── R*.json                    # All 22 Tier-2 5-fold Sparse-RGB / 3D Video experiment results
│       ├── rgb_hardware_benchmark.json# Real RTX 3060 NVML GPU + Ryzen 5600 RAPL CPU + V-JEPA 2 Teacher ref
│       └── rgb_oof_analysis.json      # Per-fold std, per-behavior errors, edge ensembles, causal streaming
├── prepare_teacher_and_features.py    # Reconstruct 37-run teacher soft targets + isolated pose features
├── models.py                          # Tier-1 NanoDSTCN, NanoHybrid, PicoMLP, PicoLinear, GBDT + QAT
├── run_ablations.py                   # Run all 91 Tier-1 5-fold CV experiments
├── export_c99_and_benchmark.py        # Export bit-exact C99 INT8/GBDT headers & verify diff = 0.0
├── rapl_measure.py                    # Real Linux Intel/AMD RAPL hardware energy harness
├── pack_rgb_clips.py                  # Fast 12-core uint8 RGB clip pre-packer (person + full views)
├── run_rgb_distill_suite.py           # Full Tier-2 5-fold RGB / 3D Video KD + BN-folded INT8/INT4 PTQ suite
├── analyze_rgb_oofs.py                # Per-behavior errors, fold stability, edge ensembles & causal streaming
├── bench_rgb_hardware.py              # Real GPU NVML + CPU RAPL + V-JEPA 2 Teacher benchmark
└── make_plots_and_report.py           # Regenerate all 4 figures, unified CSV, and report
```

---

## Quick Start & Reproduction

### 1. Embed a Tier-1 Bare-Metal C99 Edge Model (Zero Dependencies)

Compile this smoke test from the repository root with `cc -std=c99 -O3 -Iedge_distill example.c -lm -o example`. Replace the zero inputs with the ten frames of 48 pose features and their 384 summary features for real inference.

```c
#include "exported_c99/D_NanoHybrid_c24_h32_p48_10fps_KD.h"
#include <stdio.h>

int main(void) {
    float sequence[10 * 48] = {0};
    float stats[384] = {0};
    float score = D_NanoHybrid_c24_h32_p48_10fps_KD_predict(sequence, stats);
    printf("%.6f\n", score);
    return !(score >= 0 && score <= 1);
}
```

### 2. Reproduce Tier-1 Pose-Only Distillation (CPU, ~18 min)

```bash
python3 edge_distill/prepare_teacher_and_features.py
python3 edge_distill/run_ablations.py
python3 edge_distill/export_c99_and_benchmark.py
sudo python3 edge_distill/rapl_measure.py
```

### 3. Reproduce or Extend Tier-2 Sparse-RGB / 3D Video Distillation (GPU)

The teacher targets (`artifacts/teacher_9class_targets.npz`, 191 KB) are checked directly into Git — you do **not** need the 14 GB 37-run teacher checkpoints to train new Tier-2 students!

1. Download the `data-slayer-4` competition frames via `kagglehub.competition_download('data-slayer-4')`.
2. Pack `10f x 192x192` uint8 RGB arrays (person-crop + full-frame):
   ```bash
   python3 edge_distill/pack_rgb_clips.py
   ```
3. Run the 5-fold distillation suite (supports `--diag` for Fold-0 prototyping, `--shard 0/1 --num-shards 2` for 2-GPU parallelism, and automatic skip-if-done):
   ```bash
   CUDA_VISIBLE_DEVICES=0 python3 edge_distill/run_rgb_distill_suite.py --shard 0 --num-shards 2
   CUDA_VISIBLE_DEVICES=1 python3 edge_distill/run_rgb_distill_suite.py --shard 1 --num-shards 2
   ```
4. Analyze OOFs & benchmark real GPU/CPU power:
   ```bash
   python3 edge_distill/analyze_rgb_oofs.py
   sudo python3 edge_distill/bench_rgb_hardware.py
   ```
5. Regenerate all figures & report:
   ```bash
   python3 edge_distill/make_plots_and_report.py
   ```
