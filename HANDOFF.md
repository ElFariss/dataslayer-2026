# Data Slayer 4.0 — Handoff (20 Nov 2026)

Kaggle `data-slayer-4`: binary exam-cheating classification of **1-second, 30-frame test windows** (1,515 `test_seq_*`),
metric **F1-macro**. Competition ends **~30 Nov 2026**; 3 submissions/day, quota resets **07:00 WIB**.
Full chronological log of every run, command and number: [RUN_MANIFEST.md](RUN_MANIFEST.md). This file is the summary.

## 1. Read this first — the rules invalidate most of what is on the leaderboard

Two rules surfaced on 19–20 Nov (competition FAQ):

- **Independent prediction**: each test sample must be predicted on its own.
- **FAQ 68**: test data may be used **only for inference**. Any analysis of it, even "checking colour statistics for
  domain shift or checking video resolution", is **not allowed**.

| Pipeline piece | How it touches the test set | Status |
|---|---|---|
| Group decode (top-4 of 8 per subject+angle cluster) | clusters test chains, ranks them against each other | ❌ not allowed |
| Test-chain reconstruction (`scripts/05`, `06`, `test_chains.csv`) + hybrid/video decode | links test windows into videos, averages across them | ❌ not allowed |
| Cross-second temporal model (seq2 transformer/BiLSTM, `--arch transformer/bilstm`) at test time | each test window's score uses its neighbours | ❌ not allowed |
| Inputs that need chains: `sec_idx` one-hot, `--baseline` intro deltas, `--ctx` 2-s context, chain-level logits | position/neighbour info | ❌ not allowed |
| `mp30_test.npz` / `sig_test.npz` (`scripts/33`, `35`) | ran `RunningMode.VIDEO` across reconstructed `test_chains.csv` | ❌ not allowed (`50_mp30_compliant.py` fixes this) |
| Domain / HDR probes (`scripts/10`, `11`), "test is 640×360" finding | analysed test resolution and colour | ❌ the FAQ 68 example |
| Training frames extracted at 640×360 *to match test* | design choice taken from that test analysis | ⚠️ tainted motivation; user to decide or ask organisers |
| H2 label rule (window positive iff cheat video and sec ≥ 7) | hypothesis confirmed with leaderboard probe submissions | ⚠️ grey area, needs an audit |
| Per-window models and features: LoRAs, MediaPipe, WiLoR, SAM 3D, V-JEPA tokens, SeedVR2 SR | one window in, one prediction out | ✅ allowed |

**Consequence.** Every submitted file that scored well (B 0.9866, C2 0.9841, E1 0.9683, A0 0.9451) uses chains and
cross-window decoding, so **none is a valid final selection**. All "group F1" and "hybrid" OOF numbers in RUN_MANIFEST
are chain-level and do not transfer to a compliant model. The old recommendation "final = B + C2" is withdrawn.

## 2. What is still valid

- **Train facts**: 416 `.MOV` (26 subjects × 16 videos = 8 behaviours × front/side), 1280×720 HEVC ~30 fps, 13.6–18.6 s.
  Each subject+angle group holds one video per behaviour.
  - Normal: Checking_Smartwatch, Looking_Around, Thinking, Writing_Answers.
  - Cheat: Looking_Under_the_Desk, Reading_Hidden_Notes, Repeated_Peeking, Using_Smartwatch.
- **Folds**: 5-fold subject split (`artifacts/folds.csv`, `windows.csv` column `fold`); 3-fold split
  (`artifacts/folds3.csv`, column `fold3`) for the big LoRAs and SeedVR2.
- **Windows**: `campaign_data/windows.csv` = 6,456 non-overlapping 1-s train windows (`clip_id`, `video_id`, `sec_idx`,
  `start_frame`, `target_h2`, …). Training labels are our choice; the H2 rule needs the audit above.
- **Per-window feature caches** (all on the L40 box under `/tmp/ds4-faris/`; locally where noted):

  | Feature | Frames / window | Location (L40) | Script |
  |---|---|---|---|
  | MediaPipe 10 fps IMAGE mode (`mp_train/test.npz`) | 10 | `seqdata/mp_{train,test}.npz` (local `mp_feats/`) | `scripts/25` |
  | MediaPipe 30 fps **chain-free** (`mp30_clean_*`, running) | 30 | `seqdata/mp30_clean_{train,test}.npz` (`scripts/33` `mp30/` excluded on test!) | `scripts/50` |
  | MediaPipe, the 16 V-JEPA frames | 16 | `mp16/mp16_{train,test}.npz` | `scripts/38` |
  | WiLoR 3D hands, 360p | 16 | `wilor/wilor360_*` → `seqdata/pose/wilor360_*` | `scripts/41`, `42` |
  | WiLoR on real 720p (train only, gate) | 16 | `wilor/wilor720_*` | `scripts/41 --res 720` |
  | WiLoR on SeedVR2 crops | 16 | `wilor/wilorsr_train_part0L40.npz` (2,074 train windows), `wilorsr_test_part0C.npz` (all 1,515 test; also local `sr_feats/`) | `scripts/41 --res sr` |
  | SAM 3D Body (MHR70 body + hands, 3D) | 8 | `sam3d/sam3d_*` → `seqdata/pose/sam3d_*` (torso-frame, rotation-invariant) | `scripts/44`, `42` |
  | Frozen V-JEPA 2 ViT-g tubelet tokens | 16 | `seqdata/train_sq384_tmean.npy` etc. (local `stage_l40/*.npy`, git-ignored) | `scripts/14` |
  | LoRA per-window OOF/test probs (DINOv3 H+/7B, V-JEPA-g) | — | `colab_results/*`, `stage_l40/exp*_test_probs.npy` | `scripts/17`, `19`, `src/exp1` |

  `exp2b`'s "temporal" head is `attn_pool` over the frames **inside** a window, so it is per-window. Check that its
  inputs never cross a window boundary before relying on it.

## 3. Reference results (chain-level, **not** compliant — for ranking feature sets only)

OOF hybrid / group F1 (5 seeds unless noted):

| Model | Hybrid | Group |
|---|---|---|
| V-JEPA + MediaPipe, cross-second transformer | 0.9271 | 0.9585 |
| + WiLoR 3D hands (`w360_vjepa+mp+pose_tf`) | 0.9340 | 0.9705 |
| SAM 3D pose only (`s3d_pose_tf`) | **0.9568** | **0.9742** |
| broad ensemble (C2 members) | 0.9414 | 0.9653 |
| ⅓ broad + ⅓ SAM 3D pose + ⅓ WiLoR | 0.9598 | 0.9803 |
| V-JEPA 2.1 ViT-G frozen, no temporal model (`v21raw_none_l0`, per-window head) | 0.8324 | 0.8960 |

Takeaways that should carry over:

- 3D pose in a torso frame is the strongest signal found: SAM 3D pose alone beats every video model.
- WiLoR on real 720p gave at most +0.01 over 360p, so super-resolution has a small ceiling.
- The remaining errors are mostly Peeking ↔ Watch and side-view cases.

## 4. Recommended next steps (compliant)

1. **Per-window baseline.** `scripts/24_seq2.py` with `--arch none --logits 0` and no `sec_idx`/baseline/ctx inputs.
   Still to change in the code: `24_seq2.py` always appends the `sec_idx` one-hot (`xx_tr = [oh(sec_idx)]`), which must
   be dropped, and it trains on video batches (fine at train time, but no test-time cross-window inputs).
   - Inputs: V-JEPA tokens + per-frame pose (SAM 3D / WiLoR / MediaPipe) through the within-second FrameBranch GRU.
   - Score window-level F1-macro on OOF, with one fixed threshold chosen on OOF train predictions.
2. **Distillation.** Teacher = cross-second model on train (OOF probabilities, already in `seq2_results/`). Student =
   per-window model trained on soft teacher labels + true labels. Only the student runs on test.
3. **Within-window motion.** SAM 3D / WiLoR at 30 fps inside the second (hand speed, fingertip → other-wrist
   trajectories); frame-difference features.
4. **Sliding-window augmentation on train.** Windows at any frame offset (e.g. stride 5): cheap for MediaPipe (mp30
   covers every frame); SAM 3D and V-JEPA need re-extraction.
5. **Self-supervised learning on train only.** Masked prediction or contrastive learning across nearby seconds of the
   same train video. No pseudo-labelling or any training on test windows.
6. Resolve the 640×360 / H2 questions (section 1) before picking final submissions.

Repeated_Peeking needs more than one second to see the "again", so expect compliant scores well below the
chain-level numbers above.

## 4b. Compliant per-window results & running L40 campaigns (20 Nov 2026)

All evaluations below use **5-fold nested out-of-fold threshold calibration** on `target_h2` (strictly single-window inference, `batch_size=1` vs batched verified `< 4e-7` diff; `mp30`/`sig` excluded):

| Model / Family | Seeds | F1_nest | F1@0.5 | AUC | Notes |
|---|---|---|---|---|---|
| 5 V-JEPA LoRAs baseline (`lora3:vjg_*`, 3-fold split caveat) | 5 | 0.8276 | 0.8215 | 0.8886 | `Repeated_Peeking` sec≥7 err 0.864 |
| `gbdt_kinematic` (`scripts/47`, LGB bin/beh9 + CatBoost on `sam3d+wilor+mp`) | 1 | 0.8224 | 0.8230 | 0.8933 | `lgb_beh9` alone 0.8241; Peek err 0.510 |
| `c0_all_base` (`scripts/46`, dual-path, Mixup 0.4, 8 ep) | 5 | 0.8164 | 0.8097 | **0.8977** | `c0_sam3d` 0.8006, `c0_s3d_vjepa` 0.8027, `c0_vjepa_mp` 0.7671 |
| `c3b_causal_iid` (`--causal-cf 0.10 --causal-adv 0.05`, i.i.d.) | 3 | 0.8172 | 0.8072 | 0.8943 | fixed 4-group batch bias (`c3_causal` 0.7719) |
| `c2b_jepa_joint` (joint within+xmodal+future JEPA, no Stage-1 collapse) | 3 | 0.8150 | 0.8039 | 0.8939 | fixed Stage-1 collapse (`c2_jepa_future` 0.7892) |
| `c4_selfaug` (mod/span/chan drop + speed warp + FGM + EMA) | 3 | 0.8037 | **0.8136** | 0.8972 | Peek err 0.508; +`c0_all_base` → F1@0.5 0.8179 / AUC 0.8995 |
| `c5b_distill` (fold-strict 4-way inner-CV cross-second teacher `0.892–0.921`) | 3 | 0.8035 | 0.7943 | 0.8926 | `UseSW` err improved; teacher `sec_idx` calibration gap |
| `c6_combined` (`--self-aug 1` + joint JEPA + i.i.d. causal) | 5 | 0.8079 | 0.8089 | 0.8975 | `c6_combined_gru` (5 seeds): 0.8016 / 0.8045 / 0.8927 (`UseSW` err 0.227) |
| `c7_gru_base` (`46_compliant_win`, 1L BiGRU, sq384) | 5 | 0.8167 | 0.8071 | 0.8967 | `c7_both_base` 0.8096, `c7_rect_base` 0.8094; EMA variants lagged (`0.7649–0.8014`) |
| **`c8_tcn_mp30`** (Dilated 1D TCN, 4 mods — pre-`mod_order`-fix) | 5 | **0.8256** | 0.8101 | 0.8993 | **#1 single compliant family** (beats `lora3:s44` 0.8241 & `gbdt_kinematic` 0.8224!) |
| **`c9_gru_mp30`** (BiGRU + **real 5-mod 30 fps `mp30`**) | 5 | **0.8250** | 0.8089 | **0.8999** | **Front 0!** `+0.0083` F1 over `c7_gru_base` (`0.8167`); `c9_tcn_mp30` hit **AUC 0.9022** (`F1 0.8184`) |
| `gbdt_kinematic_mp30` (`scripts/47 --use-mp30 1`, L40 CPU) | 1 | 0.8186 | **0.8241** | 0.8967 | Real 30 fps `mp30` added (+0.0034 AUC over `gbdt_kinematic`) |
| `c8_tf_mp30_causal_jepa` (Transformer + causal + joint JEPA, 4 mods) | 5 | 0.8177 | 0.8082 | 0.8960 | `c8_tcn_mp30_both_selfaug`: 0.8030 / F1@0.5 0.8146 / AUC 0.8981 |
| **`strict5f_diverse`** (13 neural fams + 2 GBDTs, 100% 5-fold) | — | 0.8216 | 0.8286 | 0.9049 | 100% 5-fold aligned (duplicate `c8_gru_mp30` excluded) |
| **`strict5f_stack`** (nested LR stack, 100% 5-fold aligned) | — | **0.8303** | **0.8307** | **0.9060** | **Beats 5-LoRA baseline (`0.8276`) strictly on 5-fold features alone** |
| **`full_struct`** (5f neural + GBDTs + calibrated 5f/3f LoRAs) | — | 0.8319 | 0.8312 | 0.9169 | 3f/5f split caveat on 3-fold LoRAs |
| **`full_stack`** (nested LogisticRegression on `full_struct` members) | — | **0.8424** | **0.8472** | **0.9183** | Held submission: `submissions/sub_compliant_v1.csv` (274/1515 pos) |

### Non-Dominated Research Pareto Audit (`pareto_research/round-003-*`, 32 completed 5-fold designs)
- Schema: `ds4-compliant-win-v1` (`3d412a5d71d9`). Computed via `scripts/51_pareto_audit.py` + `non-dominated-research/scripts/search.py` (strictly single 5-fold cohort, recomputed from saved `oof.csv`).
- **Front 0 (3 non-dominated designs)**: `c8_tcn_mp30` (`0.8256`, `nov=0.0789`), `c9_gru_mp30` (`0.8250`, `AUC=0.8999`, `nov=0.1217`), `gbdt_kinematic` (`0.8224`, `nov=0.7000`).
- **Bug catch & fix**: In `c8_*`, `scripts/46_compliant_win.py` line 825 had hardcoded `mod_order = ("sam3d", "wilor", "mp", "vjepa")`, silently dropping `"mp30"` (making `c8_gru_mp30` an exact duplicate of `c7_gru_base`, now excluded from ensemble & Pareto archive, and proving `c8_tcn_mp30`'s `0.8256` came purely from the dilated TCN architecture!). Fixed line 825 with `"mp30"` + `assert set(mod_order) == set(x_tr_raw.keys())` + `"mod_order"` logged in `result.json`, verified in `c9_*`.

### Durable `tmux` Campaigns (Updated 21 Nov 01:13 WIB)
- **Completed**: `ds4-mp30-clean` (`MP30_CLEAN_DONE`), `ds4-feat-sweep` (`FEAT_SWEEP_DONE`), `ds4-gbdt-mp30` (`GBDT_MP30_DONE`, 21:44 WIB), `ds4-c8-mp30` (`C8_MP30_DONE`, 22:10 WIB), `ds4-c9-real-mp30` (`C9_REAL_MP30_DONE`, 01:07 WIB — all 20 runs synced).
- **Active on L40 (zero local training)**:
  1. **`ds4-jepa-lora`** (GPU 2, `/tmp/ds4-faris/run_jepa_lora.sh`): `vjg_jepa_h2_rect256` finished fold 0 (`compliance check PASSED max_abs_diff=4.506e-05`) and is now on `f=1 ep=1/3`, followed by `vjg_jepa_h2_sq384`. Marker: `VJEPA_JEPA_LORA_DONE`.

Check command:
```bash
ssh -J faris@100.98.169.42 -p 1004 pityudhistira28@gpu-labkc.ub.ac.id 'tmux ls; ls -la /tmp/ds4-faris/compliant_runs/*_DONE 2>/dev/null; tail -n 8 /tmp/ds4-faris/compliant_runs/logs/ds4-jepa-lora.log'
```

## 5. SeedVR2 super-resolution — state

- SeedVR2-3B LoRA (r32, 58.8M params) fine-tuned per `folds3` fold on 360p → original 720p train frames. Held-out PSNR:
  fold 0 34.84, fold 1 34.19, fold 2 33.58 dB, against bicubic 33.50 / 32.78 / 32.68. Adapters:
  `/tmp/ds4-faris/sr_runs/fold{0,1,2}/lora.pt` (L40); chunked copies on rx6600 `~/ds4_sr_up/`.
- Upscaled + WiLoR done for **all 1,515 test windows** (Colab `ds4-sr-c5`, finished) and **2,074 / 6,456 train
  windows** (L40). **4,382 train windows remain**: id lists in `colab/sr_ids/rem_fold{0,1,2}.csv`.
  - Cost on Colab: 28.9 s/window on an L4 (account 2 allows one L4 session at a time), so roughly 35 L4-hours or about
    100 A100-units.
  - The user offered the A100 hub nodes: `faris` was idle with 80 GB free on 19 Nov; `adit` showed "token missing".
- Train and test SR are both per-window, so the SR features are compliant. Their value is limited (see the 720p gate).

## 6. Compute and access

- **L40 box** (3× L40 46 GB, shared with other users, 80 CPUs, 283 GB RAM): `ssh -J faris@100.98.169.42 -p 1004
  pityudhistira28@gpu-labkc.ub.ac.id`. Work dir `/tmp/ds4-faris` (mode 700). Logs `~/faris/projects/dataslayer-2026/`.
  - Python environments in the work dir:
    - `.venv` (torch 2.13): seq2.
    - `.venv_mp`: mediapipe 0.10.21.
    - `.venv_wilor` (py3.10, torch 2.5): wilor-mini.
    - `.venv_seedvr` (py3.10, torch 2.5 + flash-attn 2.7.4).
    - `.venv_sam3d` (py3.11, torch 2.5).
  - Repos: `seedvr/`, `sam3d_repo/`. Weights: `wilor_w/`, `sam3d_w/`, `seedvr/ckpts/`.
  - **Never kill a runner shell to "detach" workers**: it closes the tmux session and kills them.
  - Forked DataLoader workers deadlock in the HEVC decoder; use `multiprocessing_context="spawn"`.
- **Colab** via `compute colab run` (runs on rx6600 in tmux, `ssh faris@100.89.211.119`).
  - Put **all options before the script name**; anything after the script is passed to the script.
  - Paid account 2: 93 units left on 20 Nov. One A100 *or* one L4 session at a time. `--max-hours` must exceed
    `--hours` + margin.
  - The script runs inside the Jupyter kernel: never `os.execv` (it replaces the kernel); run child processes instead.
  - uv on Colab defaults to the system Python 3.13; pass `--python <venv>/bin/python` to every `uv pip install`.
  - `colab upload` fails above about 50 MB (send 45 MB chunks + a non-empty `.done` marker) and into directories that
    don't exist yet.
- **A100 hub** via `compute a100` (`faris` node: 4 vCPU / 16 GB RAM cgroup, so set `OMP_NUM_THREADS=1`). Never use
  `aden`. Of the lab PCs, only `3060-3` (`compute lab`).

## 7. Security and cleanup

- Kaggle token: `~/.kaggle/access_token` (600). Never print or copy it. When it is passed to Colab via `--env`,
  redact it afterwards: `sed -i -E 's/KAGGLE_API_TOKEN=[^ ]+/KAGGLE_API_TOKEN=REDACTED/' ~/compute-jobs/<job>/run.sh`
  on rx6600. This was done for every job up to `ds4-sr-c5`.
- The Hugging Face token stays on the laptop (gated SAM 3D weights were downloaded locally and streamed to the L40).
- Faces: `review/`, `mp30/`, `signals/`, `glance_hand/`, `mp_feats/`, `sr_feats/`, frames and `stage_l40/*.npy` are
  git-ignored. No hosted VLM APIs, no public uploads.
- **Licences**:
  - WiLoR weights: CC BY-NC-ND, MANO non-commercial (used as-is).
  - SeedVR2: Apache-2.0.
  - SAM 3D Body: SAM licence.
  - Sapiens2: **not used**. Its licence bans surveillance-related R&D and biometric processing.
- **After the competition**: delete `/tmp/ds4-faris` on the L40 host (frames with faces) and `~/ds4_sr_up` on rx6600.

## 8. Script map

| Scripts | Purpose |
|---|---|
| `src/`, `scripts/00–03` | data checks, EDA, frame extraction, DINOv3 benchmarks/LoRA (`src/exp*`) |
| `04–08`, `10–12`, `26` | test probes, test-chain building, post-processing, test clusters — **test analysis, not allowed** |
| `13`, `15`, `22`, `23`, `27` | campaign inputs, seq sweeps, ensembles, group decode, ensemble evaluator (`27` scores chain-level decodes) |
| `14`, `16`, `17`, `19`, `20`, `21`, `28`, `31` | V-JEPA extraction, LoRA (V-JEPA / DINOv3), Colab LoRA bundle + collector, fine-tuned/context features |
| `24_seq2.py` | hierarchical temporal model (`--feats vjepa,mp,dino,sig,pose`, `--arch none/transformer/bilstm`, `--pose NAME`) |
| `25`, `33`, `35`, `38` | MediaPipe 10 fps / 30 fps / signals / 16 sampled frames |
| `29`, `30`, `32`, `34`, `36` | video delta, pseudo labels (excluded), review set, glance/hand features, review renders |
| `37`, `39`, `40` | V-JEPA 2.1 ViT-G extraction + Colab bundle + collector |
| `41`, `42`, `44` | WiLoR extraction (360/720/sr), pose feature builder (WiLoR + SAM 3D torso frame), SAM 3D extraction |
| `43`, `45`, `colab/colab_sr_template.py` | SeedVR2 prep/train/infer, Colab SR+WiLoR bundle |
| `46`, `47`, `48` | compliant single-window multimodal JEPA/causal/self-aug/distill (`46`), kinematic GBDT (`47`), nested-CV ensemble (`48`) |
| `49`, `50` | Level-2 pixel-space V-JEPA 2 domain-adapted LoRA (`49`), chain-free per-window 30 fps MediaPipe (`50`) |
