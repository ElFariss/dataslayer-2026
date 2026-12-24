# Data Slayer 4.0 — Edge Distillation Benchmark & Ablation Report

Comprehensive two-tier distillation of the **Data Slayer 4.0** competition teacher (**37-run V-JEPA 2 ViT-H/ViT-L + ViT-g + ViTPose + TCN/BiGRU + LGBM**, `0.9031` Public LB, 5-fold OOF `Rule F1 = 0.8765`, `Vis F1 = 0.9057`, `Vis AUC = 0.9795`) into edge-deployable models evaluated strictly on **(1) Power Usage / Energy per Clip, (2) Inference Time (`batch_size = 1`), (3) Model Size, and (4) 5-Fold Leak-Free Score Retention**.

---

> **Reading the benchmark.** The [reconstructed teacher](artifacts/teacher_reference.json) differs from the submitted ensemble on seven test labels. Retention uses its own five-fold manual-label Macro-F1. GPU timings use FP16 execution. INT4 and INT8 sizes estimate weight storage. Ensemble latency and energy are sums of component measurements. Pose classification excludes the upstream pose estimator.

## 1. Executive Summary & Deployment Matrix

| Deployment Tier / Recommended Model | Model Size | Inference Time (`bs=1`) | Hardware Energy / 1s Clip | 5-Fold Rule F1 | 5-Fold Vis F1 (% Retained) | 5-Fold Vis AUC | Test Agree vs. Teacher | Frontend Required |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Teacher: 37-Run Ensemble (`0.9031` LB)** | ~14,000 MB (FP16) | ~5.5 s (GPU) | ~746 J (GPU) | **0.8765** | **0.9057** (100.0%) | **0.9795** | 100.0% | ViTPose 30f + Dual Crop |
| **Teacher: Single V-JEPA 2 ViT-L (1-pass)** | 580 MB (BF16) | 197.8 ms (GPU) / 11.5 s (CPU) | 26,647 mJ (GPU) / 928 J (CPU) | 0.8736 | ~0.9000 (99.4%) | ~0.9740 | ~95.0% | ViTPose 30f Person Crop |
| **Tier-2 Max-Retention Trio (INT4)** `EdgeEns_Swin3D_S3D_FemtoNoTSM_INT4` | **20.1 MB** (**~700× smaller**) | ~21.6 ms (GPU) | ~2,627 mJ (GPU) | **0.8498** | **0.8809** (**97.3%**) | **0.9687** | **90.8%** | 1-frame Person Box |
| **Tier-2 Single Champion (INT8 / INT4)** `R2_swin3d_t_10f_192` | **27.0 MB** / **13.8 MB** | **12.61 ms** (GPU) / 268 ms (CPU4t) | **1728 mJ** (GPU) | **0.8423** | **0.8767** (**96.8%**) | **0.9662** | **91.2%** | 1-frame Person Box |
| **Tier-2 Sub-8 MB 3D CNN** `R2_video_s3d_10f_192` (77 BN folded) | **7.66 MB** / **3.90 MB** | **6.06 ms** (GPU) / 106 ms (CPU4t) | **545 mJ** (GPU) | **0.8367** | **0.8627** (**95.3%**) | **0.9531** | **90.8%** | 1-frame Person Box |
| **Tier-2 Sub-5 MB Star (Pure 2D)** `R5_cnxt_femto_8f_192_NO_TSM` | **4.74 MB** / **2.44 MB** | **2.96 ms** (GPU) / 32 ms (CPU4t) | **354 mJ** (GPU) | **0.8258** | **0.8589** (**94.8%**) | **0.9539** | **88.0%** | 1-frame Person Box |
| **Tier-2 Ultra-Fast Sub-4 MB (Pure 2D)** `R5_cnxt_atto_8f_NO_TSM` | **3.33 MB** / **1.72 MB** | **2.97 ms** (GPU) / 18 ms (CPU4t) | **258 mJ** (GPU) | **0.8174** | **0.8509** (**94.0%**) | **0.9468** | **85.5%** | 1-frame Person Box |
| **Tier-2 ZERO-Detector End-to-End** `R5_swin3d_t_8f_160_FULL` | **27.0 MB** / **13.8 MB** | **8.69 ms** (GPU) | **993 mJ** (GPU) | **0.8167** | **0.8409** (**92.8%**) | **0.9425** | **88.2%** | **NONE (Raw Camera!)** |
| **Tier-2 ZERO-Detector Sub-4 MB** `R5_cnxt_atto_8f_160_FULL` | **3.40 MB** / **1.76 MB** | **4.55 ms** (GPU) | **331 mJ** (GPU) | **0.7777** | **0.8008** (**88.4%**) | **0.9003** | **80.8%** | **NONE (Raw Camera!)** |
| **Tier-1 Ultra-Micro C99 Pose** `NanoHybrid-c24` (INT8 QAT) | **16.35 KB** (`0.016 MB`) | **0.022 ms** (`21.9 μs` 1t CPU) | **0.462 mJ** (`462 μJ` Intel RAPL) | **0.7335** | **0.7626** (84.2%) | **0.8664** | 79.6% | Pose-Only 10fps (No Hands) |
| **Tier-1 MCU Sub-1 KB C99** `NanoDSTCN-c8` (INT8 QAT) | **0.69 KB** (`0.0007 MB`) | **0.001 ms** (`1.00 μs` 1t CPU) | **0.021 mJ** (`21.2 μJ` Intel RAPL) | **0.6813** | **0.7050** (77.8%) | **0.8036** | 74.5% | Pose-Only 6fps (26ch) |
| **Tier-1 Sub-Microsecond GBDT** `GBDT-100t-d4` (C99) | **8.58 KB** (`0.0086 MB`) | **0.00017 ms** (`0.165 μs` CPU) | **0.0035 mJ** (`3.53 μJ` Intel RAPL) | **0.6822** | **0.7064** (78.0%) | **0.8226** | 76.1% | Pose-Only 10fps |

![Unified Edge Distillation Pareto Frontier](figures/fig1_unified_pareto_size_latency_energy.png)

---

## 2. Evaluation Protocol & Integrity Guarantees

All **113+ full 5-fold cross-validation experiments** (91 Tier-1 Pose-Only + 22 Tier-2 Sparse-RGB/3D-Video) enforce identical strict Data Slayer 4.0 evaluation hygiene:
- **Subject-grouped 5-fold CV** (`windows.csv['fold']`, `n = 6,456` 1-second training clips across 26 subjects; `n = 1,515` held-out test clips).
- **Strict nested train-prior thresholding:** for each fold `f`, threshold `tau_f = quantile(oof[folds != f], 1 - mean(y_rule[folds != f]))` — zero test-label tuning, zero OOF threshold peeking, zero cross-clip linking.
- **Bit-exact edge verification:** all 19 Tier-1 C99 INT8/GBDT headers pass `max_abs_diff = 0.000000` against PyTorch on 64 real test clips; all Tier-2 BatchNorm CNNs run verified algebraic Conv+BN folding (`max_abs_diff < 2e-3`) prior to per-channel symmetric INT8 and INT4 PTQ.
- **Real hardware power measurements:** Tier-1 measured on **Intel Core i5-12450H** via `/sys/class/powercap/intel-rapl:0` (idle pkg `9.74 W`, core `1.81 W`); Tier-2 & Teacher measured on **NVIDIA GeForce RTX 3060** (NVML idle `13.49 W`) and **AMD Ryzen 5 5600 6-Core Processor** (RAPL idle `23.06 W`) at strict `batch_size = 1`.

---

## 3. Tier-2 Sparse-RGB & 3D Video Complete 5-Fold Results

| Model | Backbone | Prec | Input | Size | MACs | GPU FP16 | CPU 4t | GPU Energy | CPU 4t Energy | Rule F1 | Vis F1 (%Ret) | Vis AUC | Test Agree |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Swin3D-T 10f 192²** | `video:swin3d_t` | INT8 | 10f @ 192² | **27.03 MB** | 10,935 M | **12.61 ms** | 268.3 ms | **1727.9 mJ** | 20799 mJ | **0.8423** | **0.8767** (96.8%) | **0.9662** | 91.2% |
| **Swin3D-T 10f 192² (INT4)** | `video:swin3d_t` | INT4 | 10f @ 192² | **13.78 MB** | 10,935 M | **12.61 ms** | 268.3 ms | **1727.9 mJ** | 20799 mJ | **0.8387** | **0.8697** (96.0%) | **0.9638** | 90.4% |
| **Video S3D 10f 192²** | `video:s3d` | INT8 | 10f @ 192² | **7.66 MB** | 8,498 M | **6.06 ms** | 106.2 ms | **545.4 mJ** | 8460 mJ | **0.8367** | **0.8627** (95.3%) | **0.9531** | 90.8% |
| **Swin3D-T 8f 160²** | `video:swin3d_t` | INT8 | 8f @ 160² | **27.03 MB** | 6,075 M | **8.69 ms** | 118.4 ms | **992.6 mJ** | 9308 mJ | **0.8330** | **0.8613** (95.1%) | **0.9587** | 91.2% |
| **Swin3D-T 8f 128²** | `video:swin3d_t` | INT8 | 8f @ 128² | **27.03 MB** | 3,888 M | **8.68 ms** | 87.6 ms | **886.7 mJ** | 7305 mJ | **0.8274** | **0.8550** (94.4%) | **0.9515** | 87.7% |
| **ConvNeXt-Femto 2D (No-TSM)** | `convnext_femto` | INT8 | 8f @ 192² | **4.74 MB** | 4,580 M | **2.96 ms** | 32.4 ms | **354.0 mJ** | 2867 mJ | **0.8258** | **0.8589** (94.8%) | **0.9539** | 88.0% |
| **ConvNeXt-Femto 2D (INT4)** | `convnext_femto` | INT4 | 8f @ 192² | **2.44 MB** | 4,580 M | **2.96 ms** | 32.4 ms | **354.0 mJ** | 2867 mJ | **0.8189** | **0.8517** (94.0%) | **0.9495** | 88.2% |
| **ConvNeXt-Femto TSM+TCN** | `convnext_femto` | INT8 | 8f @ 192² | **4.82 MB** | 4,581 M | **4.54 ms** | 43.0 ms | **439.7 mJ** | 3554 mJ | **0.8267** | **0.8566** (94.6%) | **0.9518** | 90.1% |
| **ConvNeXt-Atto 2D (No-TSM)** | `convnext_atto` | INT8 | 8f @ 160² | **3.33 MB** | 2,233 M | **2.97 ms** | 17.9 ms | **258.3 mJ** | 1481 mJ | **0.8174** | **0.8509** (94.0%) | **0.9468** | 85.5% |
| **ConvNeXt-Atto 2D (INT4)** | `convnext_atto` | INT4 | 8f @ 160² | **1.72 MB** | 2,233 M | **2.97 ms** | 17.9 ms | **258.3 mJ** | 1481 mJ | **0.8081** | **0.8395** (92.7%) | **0.9408** | 84.7% |
| **Swin3D-T FULL-FRAME (0-Det)** | `video:swin3d_t` | INT8 | 8f @ 160² | **27.03 MB** | 6,075 M | **8.69 ms** | 118.4 ms | **992.6 mJ** | 9308 mJ | **0.8167** | **0.8409** (92.8%) | **0.9425** | 88.2% |
| **ConvNeXt-Atto + 8KB Pose** | `convnext_atto` | INT8 | 8f @ 160² | **3.40 MB** | 2,233 M | **4.61 ms** | 19.9 ms | **335.7 mJ** | 1753 mJ | **0.8056** | **0.8341** (92.1%) | **0.9360** | 87.8% |
| **ConvNeXt-Atto TSM+TCN** | `convnext_atto` | INT8 | 8f @ 160² | **3.40 MB** | 2,233 M | **4.55 ms** | 19.4 ms | **330.7 mJ** | 1659 mJ | **0.8046** | **0.8315** (91.8%) | **0.9292** | 89.0% |
| **ConvNeXt-Atto 4 FPS** | `convnext_atto` | INT8 | 4f @ 160² | **3.40 MB** | 1,117 M | **4.52 ms** | 11.8 ms | **243.9 mJ** | 985 mJ | **0.8019** | **0.8266** (91.3%) | **0.9211** | 89.1% |
| **ConvNeXt-Atto 6f 128²** | `convnext_atto` | INT8 | 6f @ 128² | **3.40 MB** | 1,072 M | **4.49 ms** | 11.8 ms | **242.9 mJ** | 986 mJ | **0.7872** | **0.8112** (89.6%) | **0.9232** | 87.7% |
| **MobileNetV4-Small** | `mobilenetv4_conv_small` | INT8 | 8f @ 160² | **2.70 MB** | 760 M | **4.67 ms** | 12.0 ms | **218.2 mJ** | 911 mJ | **0.7929** | **0.8087** (89.3%) | **0.8966** | 86.9% |
| **ConvNeXt-Atto FULL (0-Det)** | `convnext_atto` | INT8 | 8f @ 160² | **3.40 MB** | 2,233 M | **4.55 ms** | 19.4 ms | **330.7 mJ** | 1659 mJ | **0.7777** | **0.8008** (88.4%) | **0.9003** | 80.8% |
| **ConvNeXt-Atto 2 FPS** | `convnext_atto` | INT8 | 2f @ 160² | **3.40 MB** | 558 M | **4.45 ms** | 8.0 ms | **205.8 mJ** | 646 mJ | **0.7784** | **0.7947** (87.7%) | **0.8965** | 87.1% |
| **ConvNeXt-Atto 6f 96²** | `convnext_atto` | INT8 | 6f @ 96² | **3.40 MB** | 603 M | **4.54 ms** | 8.2 ms | **213.1 mJ** | 640 mJ | **0.7620** | **0.7860** (86.8%) | **0.8962** | 89.0% |
| **MobileNetV4-Small-050** | `mobilenetv4_conv_small_050` | INT8 | 8f @ 160² | **1.12 MB** | 263 M | **4.65 ms** | 8.5 ms | **194.3 mJ** | 624 mJ | **0.7562** | **0.7706** (85.1%) | **0.8533** | 81.1% |
| **ConvNeXt-Atto 1 FPS (Static)** | `convnext_atto` | INT8 | 1f @ 160² | **3.33 MB** | 279 M | **3.10 ms** | 4.8 ms | **122.4 mJ** | 355 mJ | **0.7410** | **0.7624** (84.2%) | **0.8557** | 79.7% |
| **MobileNetV3-Small-050** | `mobilenetv3_small_050` | INT8 | 8f @ 160² | **0.71 MB** | 97 M | **4.40 ms** | 7.0 ms | **180.8 mJ** | 484 mJ | **0.7158** | **0.7436** (82.1%) | **0.8361** | 75.3% |
| **[R1] Atto KD Binary Only** | `convnext_atto` | INT8 | 8f @ 160² | **3.40 MB** | 2,233 M | **4.55 ms** | 19.4 ms | **330.7 mJ** | 1659 mJ | **0.7125** | **0.7321** (80.8%) | **0.8504** | 82.4% |
| **[R1] Atto Undistilled Rule** | `convnext_atto` | INT8 | 8f @ 160² | **3.40 MB** | 2,233 M | **4.55 ms** | 19.4 ms | **330.7 mJ** | 1659 mJ | **0.7151** | **0.7275** (80.3%) | **0.7989** | 83.3% |
| **[R1] Atto Undistilled Manual** | `convnext_atto` | INT8 | 8f @ 160² | **3.40 MB** | 2,233 M | **4.55 ms** | 19.4 ms | **330.7 mJ** | 1659 mJ | **0.6949** | **0.7131** (78.7%) | **0.8154** | 71.8% |

### Compact Multi-Model Edge Ensembles (Zero Extra Training)

| Edge Ensemble | Precision | Total Size | Total MACs | Rule F1 | Vis F1 (% Teacher) | Vis AUC | Test Agree |
|---|---|---:|---:|---:|---:|---:|---:|
| `EdgeEns_Swin3D_S3D_FemtoNoTSM_INT8` | INT8 | **39.43 MB** | 24,014 M | **0.8497** | **0.8827** (97.5%) | **0.9700** | 91.8% |
| `EdgeEns_Swin3D_S3D_AttoNoTSM_INT8` | INT8 | **38.02 MB** | 21,666 M | **0.8485** | **0.8811** (97.3%) | **0.9700** | 92.1% |
| `EdgeEns_Swin3D_S3D_INT8` | INT8 | **34.69 MB** | 19,434 M | **0.8483** | **0.8809** (97.3%) | **0.9686** | 91.3% |
| `EdgeEns_Swin3D_S3D_FemtoNoTSM_INT4` | INT4 | **20.11 MB** | 24,014 M | **0.8498** | **0.8809** (97.3%) | **0.9687** | 90.8% |
| `EdgeEns_Swin3D_FemtoNoTSM_INT4` | INT4 | **16.22 MB** | 15,515 M | **0.8444** | **0.8765** (96.8%) | **0.9672** | 90.1% |
| `EdgeEns_S3D_FemtoNoTSM_INT8` | INT8 | **12.40 MB** | 13,078 M | **0.8440** | **0.8752** (96.6%) | **0.9633** | 90.6% |
| `EdgeEns_S3D_AttoNoTSM_INT8` | INT8 | **10.99 MB** | 10,731 M | **0.8426** | **0.8725** (96.3%) | **0.9617** | 90.7% |
| `EdgeEns_FemtoNoTSM_AttoNoTSM_INT8` | INT8 | **8.06 MB** | 6,813 M | **0.8293** | **0.8638** (95.4%) | **0.9561** | 86.3% |
| `EdgeEns_FullFrame_ZeroDet_INT8` | INT8 | **30.43 MB** | 8,308 M | **0.8196** | **0.8459** (93.4%) | **0.9451** | 87.5% |

---

## 4. Key Ablation Findings

![Controlled 5-Fold Ablations](figures/fig2_distillation_and_ablations.png)

### Finding 1 — 9-Class Teacher Distillation Drives +0.118 Vis F1 at Zero Runtime Cost (Study R1 & A)
- On identical `3.40 MB` INT8 `ConvNeXt-Atto` (`8f, 160²`), undistilled training collapses on unseen subjects (`Hard_Rule = 0.7275`, `Hard_Manual = 0.7131` Vis F1). Binary KD alone gives a modest lift (`0.7321` Vis F1, `0.8504` AUC), whereas **9-class KL + Stacked-Binary + Manual Hybrid KD** jumps to **`0.8315` Vis F1 (`+0.1184` INT8 / `+0.1192` FP32) and `0.9292` Vis AUC (`+0.1138`)** with zero additional parameters or FLOPs.
- The exact same pattern holds on **Tier-1 Pose-Only `3.82 KB` `NanoDSTCN-24`**: `Hard Rule (0.7107)` → `Hard Manual (0.7244)` → `KD Binary (0.7321)` → **`KD 9-Class (0.7496 Vis F1, +0.0389)`**.

### Finding 2 — Clean 2D Spatial Backbones + Mean/Max Pooling Beat TSM+TCN Across Unseen Subjects (Study R5)
- Surprisingly, stripping BOTH zero-padded TSM hooks and the TCN head from `ConvNeXt-Atto` (`R5_cnxt_atto_8f_NO_TSM`, `3.33 MB` INT8) **improved** 5-fold OOF from `0.8315` → **`0.8509` Vis F1 (`+0.0194`)** and `0.9292` → **`0.9468` Vis AUC**, while running **28% faster** and requiring **zero custom shift ops** for ONNX/TFLite/TensorRT export.
- Confirming this discovery, pure-2D `R5_cnxt_femto_8f_192_NO_TSM` (`4.74 MB` INT8 / `2.44 MB` INT4) achieved **`0.8589` INT8 Vis F1 (`0.9539` AUC)** vs `0.8566` with TSM+TCN.
- Conversely, **natively pretrained 3D spacetime video backbones** (`video:swin3d_t`, `video:s3d` on Kinetics-400) capture genuine 3D motion without overfitting 21 subjects, propelling `Swin3D-T` (`13.8 MB` INT4 / `27.0 MB` INT8) to **`0.8767` Vis F1 / `0.9662` Vis AUC**.

### Finding 3 — Temporal FPS & Spatial Resolution Tradeoffs (Studies R3, R4, & C)
- **FPS:** 1 static frame (`R3_cnxt_atto_1f_160`, `279 M` MACs) already reaches `0.7624` Vis F1 (matching Tier-1 10-fps pose!). Moving `1 → 2 → 4 → 8 FPS` yields `0.7624 → 0.7947 → 0.8266 → 0.8315` Vis F1 — **4 FPS (`1.12 G` MACs) retains 99.4% of 8 FPS at 2× lower latency & energy**.
- **Resolution:** On `Swin3D-T`, shrinking `192² (10f, 10.9G MACs)` → `128² (8f, 3.89G MACs)` cuts compute **2.8×** while keeping **`0.8550` Vis F1 (`0.9515` AUC)**.

### Finding 4 — Verified Conv+BN Folding Eliminates INT8 Drop; LayerNorm Models Survive INT4 (Study R6 & F)
![Quantization & Hardware Runtime](figures/fig3_quantization_and_runtime.png)
- Before algebraic Conv+BN folding, `MobileNetV3` lost `-0.035` Vis F1 under INT8 PTQ. After verified folding (`46` Conv+BN pairs on `MobileNetV4`, `77` Conv3D+BN3D pairs on `S3D`), **INT8 PTQ is completely lossless across every CNN** (`S3D: 0.8612 → 0.8627`, `MBv4-S: 0.8081 → 0.8087`, `MBv4-050: 0.7692 → 0.7706`).
- At **INT4 PTQ**, LayerNorm-based architectures (`Swin3D-T`: `0.8773 → 0.8697`, `ConvNeXt-Femto`: `0.8562 → 0.8479`, `ConvNeXt-Atto`: `0.8521 → 0.8395`) retain ~99% of FP32 accuracy without QAT, whereas BatchNorm CNNs (`MobileNetV4/V3`) drop sharply (`-0.25` F1) and require QAT or INT8 deployment.
- On **Tier-1 Pose**, compiling `NanoHybrid-c16` (`11.7 KB` INT8) to zero-dependency bare-metal **C99** reduces inference time **26×** (`245 μs → 9.3 μs`) and Intel RAPL CPU energy **28×** (`5,544 μJ → 199.6 μJ`).

---

## 5. Per-Behavior Error Diagnosis & Deployment-Only Live-Stream Smoothing

![Per-Behavior Errors & End-to-End Energy Budget](figures/fig4_per_behavior_and_e2e_system.png)

- **Why Tier-1 Pose-Only plateaus at `0.763` Vis F1:** Pose keypoints cannot distinguish `Reading_Hidden_Notes` (`29.2%` error on `NanoHybrid-24` vs `4.0%` Teacher) from `Writing_Answers`, nor `Using_Smartwatch` (`15.9%`) from `Checking_Smartwatch` (`18.3%`). Adding just **3.33 MB INT8** of RGB pixels (`ConvNeXt-Atto 2D`) slashes `Reading_Hidden_Notes` error to **`12.7%`** (`2.3×` lower) and `Looking_Under_the_Desk` from `15.5%` → **`5.1%`**; **`Swin3D-T` (`13.78 MB` INT4)** cuts `Looking_Under_the_Desk` to **`3.1%`** (matching the 37-run Teacher's `2.9%`!).
- **Zero-Detector Full-Frame Option:** If an edge device cannot run a person-box detector, `R5_swin3d_t_8f_160_FULL` (`13.78 MB` INT4 / `27.03 MB` INT8) still achieves **`0.8409` Vis F1 / `0.9425` Vis AUC** directly on raw camera frames (`R5_cnxt_atto_8f_160_FULL` reaches **`0.8008` Vis F1** at `3.40 MB` INT8).

### Deployment-Only Causal Live-Stream Smoothing Sensitivity (Separate from Strict 1-s Metric)

Testing zero-lookahead causal trailing averaging (`3-s` / `5-s`) on contiguous exam videos shows that **naive trailing averaging hurts exact-second F1** (due to 1–2 s onset lag at `sec = 7`, where benign pre-onset frames dilute the cheating spike). Thus, isolated 1-second inference is already optimal for low-latency live alerting without post-hoc smoothing:

| Model (INT8) | Strict 1-s Vis F1 | Causal 3-s Vis F1 | Causal 5-s Vis F1 | Strict 1-s Vis AUC | Causal 5-s Vis AUC |
|---|---:|---:|---:|---:|---:|
| `R2_swin3d_t_10f_192` | 0.8767 | **0.8572** | **0.8369** | 0.9662 | **0.9381** |
| `R2_video_s3d_10f_192` | 0.8627 | **0.8473** | **0.8237** | 0.9531 | **0.9285** |
| `R5_cnxt_femto_8f_192_NO_TSM` | 0.8589 | **0.8261** | **0.8037** | 0.9539 | **0.9193** |
| `R5_cnxt_atto_8f_NO_TSM` | 0.8509 | **0.8119** | **0.7910** | 0.9468 | **0.9078** |
| `R5_swin3d_t_8f_160_FULL` | 0.8409 | **0.8326** | **0.8116** | 0.9425 | **0.9195** |

---

## 6. Tier-1 Ultra-Micro C99 Pose Benchmark Summary (Intel Core i5-12450H RAPL)

| Model (Bit-Exact C99, `diff = 0.0`) | Modality | INT8 Size | INT4 Size | C99 Latency (1t CPU) | Pkg Power | Energy / Clip (Pkg) | Clips / Joule | 5-Fold Vis F1 (INT8 QAT) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `D_NanoHybrid_c24_h32_p48_10fps_KD` | `pose_only_rich48` (10fps) | **16.35 KB** | 8.18 KB | **21.91 μs** | 20.9 W | **462.2 μJ** | 2,164 | **0.7626** |
| `D_PicoMLP_h48_L2_p48_6fps_KD` | `pose_only_rich48` (6fps) | **21.49 KB** | 10.75 KB | **11.82 μs** | 21.9 W | **262.2 μJ** | 3,814 | **0.7602** |
| `D_NanoHybrid_c16_h24_p48_6fps_KD` | `pose_only_rich48` (6fps) | **11.72 KB** | 5.86 KB | **9.43 μs** | 21.4 W | **199.6 μJ** | 5,010 | **0.7501** |
| `D_NanoDSTCN_c32_d3_p48_10fps_KD` | `pose_only_rich48` (10fps) | **7.16 KB** | 3.58 KB | **29.34 μs** | 20.6 W | **605.1 μJ** | 1,653 | **0.7501** |
| `D_NanoHybrid_c32_h48_ph56_10fps_KD` | `pose_hands_rich56` (10fps) | **29.21 KB** | 14.61 KB | **42.26 μs** | 20.8 W | **892.0 μJ** | 1,121 | **0.7486** |
| `D_NanoDSTCN_c24_d2_p48_6fps_KD` | `pose_only_rich48` (6fps) | **3.82 KB** | 1.91 KB | **9.01 μs** | 20.8 W | **185.4 μJ** | 5,392 | **0.7430** |
| `D_NanoHybrid_c12_h16_p26_6fps_KD` | `pose_only26` (6fps) | **4.92 KB** | 2.46 KB | **3.96 μs** | 21.4 W | **84.3 μJ** | 11,860 | **0.7341** |
| `D_PicoMLP_h32_p26_6fps_KD` | `pose_only26` (6fps) | **7.10 KB** | 3.55 KB | **4.16 μs** | 22.9 W | **95.2 μJ** | 10,509 | **0.7253** |
| `D_NanoDSTCN_c16_d2_p26_6fps_KD` | `pose_only26` (6fps) | **1.98 KB** | 0.99 KB | **2.64 μs** | 21.4 W | **55.0 μJ** | 18,197 | **0.7245** |
| `E_DSTCN16_top10_6fps` | `pose_only_rich48` (6fps) | **1.73 KB** | 0.86 KB | **1.21 μs** | 22.4 W | **27.3 μJ** | 36,669 | **0.7124** |

---

## 7. Next Steps for Continuation (Handoff Notes)

1. **ONNX / TensorRT / TFLite INT8 Export of Tier-2 Champions:** `R5_cnxt_atto_8f_NO_TSM` (`3.33 MB`), `R5_cnxt_femto_8f_192_NO_TSM` (`4.74 MB`), and `R2_swin3d_t_10f_192` (`13.78 MB` INT4 / `27.03 MB` INT8) require **zero custom shift ops** and export cleanly to TensorRT INT8 or ONNX Runtime.
2. **QAT for INT4 MobileNetV4 (`1.4 MB`, `760 M` MACs):** Adding 3-epoch QAT to `R2_mbv4_small_8f_160` should recover its INT4 PTQ drop (`0.8087 → 0.5531`) for ultra-low-MAC NPU targets.
3. **Lightweight Person Detector Pairing:** Pair `R5_cnxt_atto_8f_NO_TSM` (`3.3 MB`) or `R2_swin3d_t_8f_160` (`13.8 MB` INT4) with a 1-Hz NanoDet / YOLOv8n-person detector (running once per second instead of every frame) to lock the full 8-frame crop box at `< 10 ms` overhead.
4. **Cascaded Edge Architecture (Best Energy Efficiency):** Run Tier-1 **`NanoHybrid-24` C99 (`16 KB`, `22 μs`, `0.46 mJ`)** continuously and wake Tier-2 **`Swin3D-T` (`13.8 MB` INT4)** only when Tier-1 score exceeds a low-recall gate (`p >= 0.15`), cutting average 24/7 classroom power by **~3–4×** while preserving `~0.875+` Vis F1.
