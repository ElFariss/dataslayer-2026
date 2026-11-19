# Overnight run manifest — 2026-11-17 (deadline 06:00 WIB = 23:00 UTC 11-16)

## Key findings (00:00–00:30 WIB)
- Metric: **F1-macro on hard labels**. Daily quota **3 submissions**, resets 07:00 WIB. External data banned.
- Test windows are new subjects (NN sim to train ≈ cross-subject level) → subject GroupKFold CV is right.
- **Test windows chain into source videos**: last frame of window A ≈ first frame of window B
  (`scripts/05_test_chain_probe.py`, `scripts/06_build_test_chains.py` → `artifacts/test_chains.csv`, 100 chains, mostly 15–17 s).
  Test ≈ 6 subjects × 16 videos; chains cluster into 12 subject+angle groups of 8 (4 normal + 4 cheat by design).
- Video-level aggregation (`scripts/08_video_postprocess.py`): mean logit over chain pos ≥ k, threshold t tuned on OOF.
  f0 ViT-H+ LoRA: window F1 0.68 → video-agg ~0.89; frozen exp2a_residual 5-fold 0.61 → 0.73.

## Jobs on faris (`compute a100 ... --node faris --project dataslayer-2026`)
- `full_autonomous` orchestrator pid 2888483 is **SIGSTOPped** (its Exp1 child pid 2900529 runs; 5 folds, ~39 min/fold, ETA ~03:20 WIB).
- `chain2` (`scripts/run_chain2.sh`): waits Exp1 → kills orchestrator → exp4 ensemble (stage1, `STAGE1_DONE`) →
  Exp2B ViT-H+ LoRA attn_pool 3 ep seed 43 (ETA ~05:00 WIB) → exp4 → `artifacts/CHAIN2_DONE`.
- `post3` (`scripts/run_post3.sh`): on STAGE1_DONE runs 08 for `exp1`, `ens1` → `POST_STAGE1_DONE`;
  on CHAIN2_DONE runs 08 for `exp2b`, `ens2` → `POST_STAGE2_DONE`. Reports in `artifacts/results/post_*.json`,
  subs `submissions/sub_{name}_vid.csv` and `sub_{name}_vidgrp.csv`.

## Check / resume
```bash
compute a100 log chain2 --node faris --project dataslayer-2026 --tail 20
compute a100 log post3 --node faris --project dataslayer-2026 --tail 20
compute a100 exec --node faris --project dataslayer-2026 -- 'grep -E "Fold .* Ep|OOF Summary" ~/.a100-jobs/full_autonomous/job.log ~/.a100-jobs/chain2/job.log | tail -5; ls artifacts/*DONE*'
```

## Final submissions plan (~05:40 WIB, local kaggle CLI, token in ~/.kaggle/access_token)
Pick 3 by OOF video F1 (from post_*.json), preferring: best ensemble `_vid`, best ensemble `_vidgrp`, best single-model `_vid`.
Fallback if Exp2B unfinished: `ens1_vid`, `ens1_vidgrp`, `exp1_vid`.

### 04:03 check-in update
- Exp1 5-fold done 04:00 WIB (slower than estimated: ~48 min/fold incl. val+test inference). ActAUC 0.837, window F1 0.656.
- Stage1 post (OOF window-level macro-F1 over all windows): exp1_vid **0.822**, exp1_vidgrp **0.857**, ens1_vid 0.812, ens1_vidgrp 0.838.
  (vidgrp OOF uses true subject+angle groups; on test only 9/12 clusters are exactly 8 → the rest fall back to threshold.)
- Exp2B started 04:01 WIB; at ~29 min/fold it ETAs ~06:25 WIB → **will not make 06:00**; leave it running for tomorrow's quota.
- **Submitted 05:39 WIB (public LB):** ens1_vidgrp **0.6467**, exp1_vid 0.6437, exp1_vidgrp 0.6382 — far below OOF 0.82–0.86.
  The video-level labeling assumption likely does not hold on test (e.g. windows may be labeled per action, not per video).
  Next: spend a submission on plain window-level `sub_exp1_dinov3_lora.csv` to tell model gap from post-processing gap.
- **Post-mortem (06:xx WIB):**
  - Colour shift ruled out: every front video is 10-bit HLG and every side video is SDR, and test front frames match our extracted train front frames (`scripts/10_domain_probe.py`, `11_hdr_probe.py`).
  - Chains are valid: test P(cheat) by chain position jumps at pos 7–8, same as train sec_idx (so chains start at video start).
  - Label hypothesis (`scripts/12_label_hypothesis.py`, exp1 OOF): if the cheat-video intro (sec<7) is labelled **normal** in test,
    our `vid` rule scores **0.651** (LB 0.644 ✔), plain window 0.70, and **hybrid** (video label for pos≥7, 0 for pos<7) **0.88**.
    Under per-video labels it would have been 0.82. → test labels look action-based, not video-based.
  - Next: submit hybrid exp1 (pos≥7 → chain label, pos<7 → 0) to confirm, then tune the onset per chain.
- **Decision for 06:00 (done):** submit `sub_exp1_vidgrp.csv`, `sub_exp1_vid.csv`, `sub_ens1_vidgrp.csv` (unless Exp2B is unexpectedly done).
```bash
compute a100 sync pull --node faris --project dataslayer-2026 submissions ./submissions
kaggle competitions submit data-slayer-4 -f submissions/<file>.csv -m "<desc>"
kaggle competitions submissions data-slayer-4
```

---
# Campaign `ds4-seq-01` (launched 2026-11-17 10:41 WIB on faris) — one-shot-training skill

- **Target / metric:** pooled macro-F1 over 6456 dev windows, window positive iff cheat video AND sec ≥ 7
  (LB probe `sub_exp1_hyb.csv` = **0.8552** confirmed this vs 0.644 for per-video labels). 5-fold subject GroupKFold.
- **Families:** `rule` (decode earlier OOF logits), `stack` (logreg/LightGBM on OOF logits + neighbours + video aggregates),
  `seq` (BiGRU/GRU/Transformer/TCN/deep-sets over per-second frozen DINOv3 S/B/L/H+ embeddings ± logits; ASHA over 60 epochs),
  `lora` (DINOv3 H+/L LoRA, targets video_sec6 / h2_all / h2_sec4, final-epoch OOF, saves fold weights + OOF embeddings).
  Proposal shares rule .03 / stack .12 / seq .85 (CPU); lora always on GPU. max_workers 2 (1 GPU + 1 CPU).
- **Gate:** 5 pilots → 7 checks (evaluator, recompute, split/inputs, leakage canary, support, baselines, subject-bootstrap
  uncertainty). Smoke campaigns `ds4-smoketest-02/03` passed the gate on faris; smoke-03 ran 216 trials + confirmation + verify.
- **Deadline:** 2026-11-17 22:01 UTC = **2026-11-18 05:01 WIB** (budget 66000 s, 10 % reserved for seed confirmation 44/55).
- **Paths (faris):** `campaigns/ds4-seq-01/` — `state.json`, `controller.log`, `gate/`, `records/`, `runs/`, `reports/`
  (`summary.json`, `report.md`, `trials.csv`, `handoff_manifest.json`), `exposure.jsonl`.
- **Commands:**
```bash
compute a100 exec --node faris --project dataslayer-2026 -- 'HF_HUB_OFFLINE=1 .venv/bin/python campaigns/ds4-seq-01/runtime/campaign.py status campaigns/ds4-seq-01'
compute a100 exec --node faris --project dataslayer-2026 -- 'HF_HUB_OFFLINE=1 .venv/bin/python campaigns/ds4-seq-01/runtime/campaign.py report campaigns/ds4-seq-01'
compute a100 exec --node faris --project dataslayer-2026 -- '.venv/bin/python campaigns/ds4-seq-01/runtime/campaign.py stop campaigns/ds4-seq-01'
compute a100 exec --node faris --project dataslayer-2026 -- 'HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 .venv/bin/python campaigns/ds4-seq-01/runtime/campaign.py resume campaigns/ds4-seq-01 --detach'
```
- **After it ends (not part of the campaign):** pick candidates from `reports/summary.json`; build test inputs
  (per-window frozen embeddings + earlier models' test logits on the 102 reconstructed chains, `artifacts/test_chains.csv`);
  apply retained fold models; check motion-feature transfer (train motion from decoded video vs test JPEGs) before using
  any `motion=True` config; then decide submissions (2 left in the quota until 07:00 WIB 18 Nov).
- **Not used:** adit (login rejected), Colab (no data channel to faris), 3060-3 (down), aden (excluded by user).

---
# V-JEPA 2 ViT-g add-on (2026-11-17 ~14:00 WIB, faris, outside the sealed campaign)
Largest V-JEPA on HF: `facebook/vjepa2-vitg-fpc64-384` (1B, ViT-g/16) + `-ssv2` (same encoder + SSv2 attentive pooler). Both cached on faris.
HF VJEPA2 RoPE assumes a square grid → scripts monkeypatch `VJEPA2RopeAttention.get_position_ids` for rectangular inputs.
1. **`vjepa`** job (`scripts/run_vjepa.sh`): `14_vjepa_extract.py` frozen embeddings, 16 frames/s, modes sq384 (384²) and rect (352×624),
   last-layer token mean (1408-d) + per-tubelet means (8×1408) → `vjepa_data/{train,test}_{mode}_{mean,tmean}.npy`
   (train rows = campaign windows.csv order, test = sample_submission order) → `16_vjepa_prep.py` (emb files + linear probe
   `vjepa_data/probe.json`, compare with DINOv3 H+) → `15_vjepa_seq_sweep.py` 2 shards, 64 runs (emb {vjg_sq384, vjg_rect,
   hplus_vjg, hplus control} × logits {none, lora_mean} × {bigru, transformer} × hidden {64,128} × seeds {11,22}, 40 epochs) →
   `vjepa_runs/<name>/result.json`, logs `vjepa_data/sweep{0,1}.log`, marker `vjepa_data/VJEPA_DONE`.
2. **`vjg_lora`** job (`scripts/run_vjepa_lora.sh`): waits for extraction, then smoke, then `17_vjepa_lora.py vjg_lora_v1`
   (ssv2 ckpt, LoRA r16 last 8/40 layers + pooler fine-tune, 16 frames 256×448, 2 epochs, target video_sec6 + behaviour aux,
   final epoch). Per-fold resumable (`vjepa_runs/vjg_lora_v1/fold{f}.npz`); outputs `oof.csv`, `test_probs.csv`, `DONE`.
```bash
compute a100 log vjepa --node faris --project dataslayer-2026 --tail 5
compute a100 log vjg_lora --node faris --project dataslayer-2026 --tail 5
compute a100 exec --node faris --project dataslayer-2026 -- 'cat vjepa_data/probe.json; cat vjepa_runs/*/result.json | .venv/bin/python -c "import sys,json;[print(round(d[\"score_hybrid\"],4),round(d[\"score_window\"],4),d[\"name\"]) for d in map(json.loads,sys.stdin.read().replace(\"}{\",\"}\n{\").splitlines())]" | sort -r | head'
```
RAM note: shared 16 GiB cgroup; these jobs compete with campaign LoRA admission (which was already RAM-blocked by other users).

## LoRA fine-tunes of the largest models on Colab (account 2 = paid, launched ~14:55 WIB 17 Nov)
- User asked: fine-tune BOTH largest models (DINOv3 ViT-7B, V-JEPA 2 ViT-g) with LoRA, then ensemble; **3-fold** subject CV
  (fixed split `artifacts/folds3.csv`, seed 2026, 9/9/8 subjects) to halve cost. The faris `vjg_lora` job was cancelled.
- Bundle: `scripts/20_make_colab_bundle.py` → `colab/colab_lora_job.py` (template `colab/colab_lora_template.py`): unpacks
  code + folds, pins packages, downloads competition data via Kaggle (env KAGGLE_API_TOKEN), re-extracts frames exactly as
  scripts/03 (md5 of reference frame checked vs faris = MATCH in selftest), smoke (auto-halves bs on OOM), full run.
  Results come back as `FOLDRESULT`/`FILERESULT` base64 lines in the job log; weights stay on the VM (lost after release).
- Jobs (tmux on rx6600): `ds4-dino7b-a100b` (A100 80GB, `19_dino_lora.py` vit_7b, 8 frames 256×448, LoRA last 8/40 on
  qkv/proj/fc1_g/fc1_x/fc2, attn_pool head, 2 epochs) and `ds4-vjepa-l4` (L4, `17_vjepa_lora.py` vjepa2-vitg-fpc64-384-ssv2,
  16 frames 256×448, LoRA last 8/40 + pooler, 2 epochs). H100/G4 rejected; only one A100 at a time on account 2. A100 = 8.88 units/h.
- Frozen V-JEPA ViT-g linear probe (`vjepa_data/probe.json`): AUC 0.73–0.74 vs DINOv3 H+ 0.64 on the same windows.
```bash
compute colab jobs
compute colab logs ds4-dino7b-a100b -n 40 | grep -v FOLDRESULT | tail
compute colab logs ds4-vjepa-l4 -n 40 | grep -v FOLDRESULT | tail
compute colab logs ds4-dino7b-a100b -n 1000000 | python3 scripts/21_collect_colab.py   # -> colab_results/<tag>/
```
- Credential note: the Kaggle token is in `~/compute-jobs/<job>/runner.sh` on rx6600 (and on the ephemeral VMs);
  scrub those runner files after the jobs finish.

## ds4-seq-01 ended early; continuation campaign ds4-seq-02 (user-approved 17 Nov ~15:50 WIB)
- ds4-seq-01 finished 14:39 WIB with `search_exhausted` (not a crash): RAM on the shared 16 GiB cgroup (other users +
  the faris V-JEPA extraction) made jobs inadmissible with no active jobs → marked `unschedulable`; each family hit
  `family_failure_limit` 3 → no searchable family → ended before confirmation. 461 jobs, reports in its `reports/`.
  Resume cannot help (families stay excluded). Lesson: keep add-on jobs off the campaign host or raise the limit.
- **ds4-seq-02**: `campaign_prep/make_config.py main2` → same sealed source/adapter, data `campaign_data2`
  (= campaign_data + `emb_vjg_sq384`, `emb_vjg_rect`), seq emb choices + 4 V-JEPA ablation anchors, family_failure_limit 25,
  search_seed 43, budget = until 2026-11-17 22:00 UTC (05:00 WIB 18 Nov). Launcher job `campaign2b`
  (`scripts/run_campaign2.sh`) waits for `vjepa_data/VJEPA_DONE`, then bundle → validate → run --detach.
```bash
compute a100 log campaign2b --node faris --project dataslayer-2026 --tail 10
compute a100 exec --node faris --project dataslayer-2026 -- 'HF_HUB_OFFLINE=1 .venv/bin/python campaigns/ds4-seq-02/runtime/campaign.py status campaigns/ds4-seq-02'
```
- Colab jobs were relaunched as `ds4-dino7b-c` (A100) and `ds4-vjepa-c` (L4) after a torchao/peft import clash.

## L40 server job (user-offered, 17 Nov ~15:45 WIB)
- Host `ssh -J faris@100.98.169.42 -p 1004 pityudhistira28@gpu-labkc.ub.ac.id` (reach it via the faris@100.98.169.42 jump host) (labkc-l40-debian, 3× L40 46 GB, shared with other users; key auth).
- tmux `ds4-vjepa-rect`: `scripts/run_l40_vjepa.sh` → same runner `colab_lora_job.py vjepa` with `--hw 352 624 --seed 22`,
  tag `vjg_lora3_rect_s22`, GPU 1 (CUDA_VISIBLE_DEVICES=1), private local dir `/tmp/ds4-faris` (mode 700: venv, data,
  frames, weights, outputs); log + result copy in `~/faris/projects/dataslayer-2026/` (NAS). Kaggle token passed via a
  600 file that the script deletes at start; kagglehub's token file is deleted right after the download.
```bash
ssh -J faris@100.98.169.42 -p 1004 pityudhistira28@gpu-labkc.ub.ac.id 'grep -v FOLDRESULT ~/faris/projects/dataslayer-2026/l40_vjepa_rect.log | tail'
ssh -J faris@100.98.169.42 -p 1004 pityudhistira28@gpu-labkc.ub.ac.id 'cat ~/faris/projects/dataslayer-2026/l40_vjepa_rect.log' | python3 scripts/21_collect_colab.py
```
- Privacy: after the competition, delete `/tmp/ds4-faris` on that host (contains competition frames with faces).

## Results 17 Nov ~21:00 WIB (OOF, pooled macro-F1 on target_h2, hybrid rule agg_start 7 / onset 7)
Colab jobs finished: dino7b_lora3 18:40, vjg_lora3 20:16 → `colab_results/<tag>/` (fold npz, oof.csv, test_probs.csv).
| model | activeAUC | videoAUC | hybrid F1 @vthr 0 | best vthr (in-sample) |
|---|---|---|---|---|
| DINOv3 ViT-7B LoRA (3f) | 0.829 | 0.908 | 0.880 | 0.895 |
| V-JEPA ViT-g LoRA (3f) | 0.851 | 0.941 | 0.899 | 0.901 |
| exp1 H+ LoRA (5f) | 0.813 | 0.893 | 0.873 | 0.881 |
| exp2b H+ LoRA (5f) | 0.838 | 0.919 | 0.885 | 0.889 |
| seq on frozen V-JEPA + LoRA logits (best sweep) | 0.875 | 0.913 | 0.901 | 0.902 |
| mean logits of all 5 | 0.898 | 0.946 | **0.911** | 0.919 |
Best-vthr column tunes the threshold on the same OOF (optimistic). Kaggle token redacted from rx6600 run.sh files.
ds4-seq-02: gate pass, search; best seq 0.9051 (vjg_sq384 + lora_mean, transformer), lora H+ 0.8963.

## FINAL SUBMISSIONS (18 Nov, before the 06:00 WIB deadline; user authorised "just submit it")
- **A** `submissions/sub_final_A0_all6.csv` (01:48 WIB): equal-weight mean of 6 members' logits (exp1, exp2b H+ LoRA; DINOv3-7B
  LoRA; V-JEPA-g LoRA 256×448 s11; V-JEPA-g LoRA 352×624 s22 (L40); seq transformer on frozen V-JEPA + lora_mean logits),
  hybrid decode (video score = mean logit pos≥7, threshold 0, label pos≥7; fragments per-window). OOF F1 0.9147.
  vthr fixed at 0 instead of the OOF-tuned +1.0: test chain scores are shifted lower (at +1.0 only 36/93 chains cheat vs
  ~half by design; at 0, 45/93). **Public LB 0.9451** (previous best 0.8552).
- **B** `submissions/sub_final_B_group_full.csv` (~02:40 WIB): A + design-aware decode — 93 full chains clustered into 12
  subject+angle groups (DINOv3-base CLS chain means, cosine average linkage); in the 10 clusters of exactly 8, top-4 chains
  = cheat. Validated by 200 simulated test-like draws of 6 train subjects: purity 0.986, F1 0.9428 vs 0.9147 (thr0),
  wins 94% / loses 7%. Differs from A on 48 windows (5 chains). **Public LB 0.9866.** Scripts: `scripts/22_final_ensemble.py`, `scripts/23_group_decode.py`.
- Quota exhausted. On Kaggle, make sure A and B are the two selected final submissions (Kaggle auto-selects best public if none chosen).
- Cleanup after the competition: delete `/tmp/ds4-faris` on the L40 host (frames with faces).

## Iterative temporal improvement (18 Nov 02:20–09:00 WIB; competition ends ~30 Nov, submit after the 07:00 reset)
All on the L40 box (`/tmp/ds4-faris`, jump host). Scripts: `scripts/25_mediapipe_extract.py` (MediaPipe face/pose/hand,
10 frames/window, head-crop face; train face/pose/hand detection 0.48/0.96/0.67), `scripts/24_seq2.py` (hierarchical
temporal model: within-second attention over V-JEPA tubelets, GRU over 10-frame MediaPipe / DINOv3-H+ streams with frame
differences, cross-second transformer/BiLSTM; 5-fold, fixed 40 epochs), `scripts/27_ensemble2.py` (local; OOF hybrid@0
and group-top4 with true groups; test group decode via `artifacts/test_clusters_full.csv` from `scripts/26_test_clusters.py`),
`scripts/28_ft_vjepa_feats.py` (fine-tuned V-JEPA features from the L40 LoRA fold weights; 3-fold).
- Round 1 (12 runs): transformer > BiLSTM; V-JEPA tubelets + logits 0.92, +MediaPipe 0.927 (2 seeds), MediaPipe-only 0.89.
- Round 2: 5-seed vjepa+mp transformer 0.9271 hybrid / 0.9585 group; both V-JEPA views and hidden 256 no gain; 60 ep noisy.
- Best ensembles so far (OOF): s2 vjepa+mp transformer (5 seeds) + vjg + vjgr + dino7b LoRAs: hybrid 0.9324 / group 0.9647
  (vs submission B recipe 0.915 / 0.945).
- Round 3 (running): + DINOv3 H+ 10 fps frame branch. Round 4 (running): fine-tuned V-JEPA features, 3-fold seq2 (`--vsrc ft`).
- Round 3: DINOv3 H+ 10 fps frame branch hurts (vjepa+mp+dino 0.9206 / 0.947; vjepa+dino 0.9156) — dropped.
- Round 5: 60 epochs ×5 seeds 0.9282 / 0.962 (≈40 ep); 3-fold stacking of LoRA logits inside seq2 0.920 / 0.958 — no gain.
- Error analysis (best ensemble, group decode): 22/416 video errors; 16 are Repeated_Peeking (cheat) ↔ Checking_Smartwatch
  (normal) swaps inside a group. Video-level "action minus intro" hand-crafted model (`scripts/29_video_delta.py`): weak
  (video AUC ≤0.82, Peeking-vs-Watch 0.66) — dropped.
- Round 6: intro-baseline deltas inside seq2 (`--baseline 1`): hybrid@0 up to 0.946 but group down to 0.945; blends with
  non-baseline models do not beat the previous best on the group decode. Best so far remains
  s2 vjepa+mp_tf_e60 + s2 vjepa+mp_transformer + 5 LoRAs: hybrid 0.9364 / group 0.9649.
- Round 7 (running): within-group pairwise ranking loss (`--rank`), batches of whole subject+angle groups.
- Round 7: ranking loss (`--rank 1`, 5 seeds) hybrid 0.9374 / group 0.9491 — no gain on the group decode.
- New default candidate **broad** = 4 seq2 families (vjepa+mp tf e60 / tf / baseline / rank, 5 seeds each) + 5 LoRAs:
  hybrid 0.9412 / group 0.9651 (Δgroup vs previous best +0.0003 ± 0.0035 by group bootstrap). Without the LoRA members the
  group decode drops 0.016 ± 0.0065 → the LoRAs carry the within-group ranking. File: `submissions/sub_C1_broad.csv`.
- Round 8: pseudo-label self-training (`--pseudo sim|deploy`, `scripts/30_make_pseudo.py`): the transductive simulation
  reproduces the teacher exactly (0.9651) → copies labels, no gain. Runs moved to `seq2_excluded/` (not valid members).
- Extra LoRA on Colab A100 (job `ds4-vjepa-sq-k12`, tag vjg_lora3_sq_k12_s33): V-JEPA-g 384², LoRA last 12 layers, seed 33.
- Round 4 (fine-tuned V-JEPA features, 3-fold seq2): 0.909 / 0.937 — worse than frozen; no ensemble gain. Round 9
  (frozen V-JEPA with 2-s context, `scripts/31_vjepa_ctx_extract.py`, 16 tokens/window): 0.902–0.925 — no gain.
- Extra LoRA vjg_lora3_sq_k12_s33 (Colab, 384², k12): 0.9085 / 0.9268 alone; added to broad → hybrid 0.9442 / group 0.9651.
- **Submitted 18 Nov 11:20 WIB: C2** `submissions/sub_C2_broad.csv` (broad: 4 seq2 families + 6 LoRAs, group decode):
  **public 0.9841** (B = 0.9866; they differ on 28/1515 windows — within public-subset noise; C2 is stronger OOF).
  Recommended final selection: B + C2. 2 submissions left on 18 Nov (UTC day), 3/day after.

## Durable LoRA batch (launched 18 Nov ~11:30 WIB; checked every 2 h, no tight monitoring — user request)
3-fold split (artifacts/folds3.csv), V-JEPA via `scripts/17_vjepa_lora.py`, DINOv3 via `scripts/19_dino_lora.py`.
- L40 GPU1 tmux `ds4-lora-vjg_lora3_sq_k12_s44`: 384², k12, seed 44, bs 4 → `/tmp/ds4-faris/ds4/vjepa_runs/<tag>/`, log `/tmp/ds4-faris/lora_<tag>.log` (ends with LORA_FINISHED).
- L40 GPU0 tmux `ds4-lora-vjg_lora3_rect_k8_s55`: 352×624, k8, seed 55, bs 4 (GPUs are shared; bs 8 OOMed).
- Colab A100 job `ds4-dino7b-k16` (tag dino7b_lora3_k16_s22): DINOv3 ViT-7B LoRA last 16/40 blocks, seed 22.
- When done: copy `oof.csv` + `test_probs.csv` into `colab_results/<tag>/` (Colab: `compute colab logs JOB -n 1000000 | python3 scripts/21_collect_colab.py`),
  then `python3 scripts/27_ensemble2.py broad <TAG>` (broad auto-includes every colab_results LoRA) and compare with C2.

## Behaviour feature engineering (18 Nov afternoon; user hypotheses)
- Error analysis of C2 on OOF (`review/C2_oof/`, 22 misclassified videos, not in git): Repeated_Peeking 8/52 missed,
  Checking_Smartwatch 6/52 false alarms; errors are within-group swaps (Peeking↔Watch 5, Peeking↔Looking_Around 2, …).
- Structure: every subject+angle group has exactly one video of each of the 8 behaviours (52/52 groups).
- `scripts/33_mp30_extract.py`: MediaPipe pose-heavy (33 pts incl. fingers) + hands at 30 fps in VIDEO tracking mode (L40,
  ~15 min). `scripts/34_glance_hand_features.py`: video-level revisit / contact features + re-ranker. Pair AUCs: max
  same-direction revisits Peeking vs Checking_SW 0.844 (ensemble 0.851); finger-to-other-wrist contact Using vs Checking_SW
  0.798 (ensemble 0.964); wrist raise ~0.5. Re-ranker best ens+0.5·LGBM 0.9678 (20 wrong, fixed 4 / broke 2) — below the
  0.003 bar and selected from 6 variants → not submitted.
- `scripts/35_frame_signals.py` + `--feats sig` in seq2: 12 per-frame 30 fps signals as a within-second stream. Round 10:
  vjepa+mp+sig transformer (5 seeds) hybrid 0.9403 (vs 0.9271) / group 0.9578 (≈); in the C2 ensemble no gain
  (group 0.9645 vs 0.9651). Conclusion: the ensemble already encodes these cues; remaining 22 videos are the hard core.
- Review renders (`scripts/36_render_review.py`, L40): `review/C2_oof_1s/<pred folder>/<video>/full_with_pose.mp4` (pose +
  hands overlay, per-second P(cheat)/target/head-dev/contact) and `1s/secNN_p…_target….mp4` (model view 448×256, 30 frames).
- Durable batch results (16:15 WIB): vjg_lora3_sq_k12_s44 done (0.9114 / 0.9267 alone) → broad 0.9442 / 0.9653 (≈ C2,
  `submissions/sub_D1_broad.csv`, not submitted). Colab `ds4-dino7b-k16` died at 14:26 (runner on rx6600 vanished; VM
  released) after folds 0–1; k16 is not better than k8 on those folds (video AUC 0.925/0.889 vs 0.931/0.900) → fold 2 not
  re-run, run dropped; token redacted. Remaining: L40 vjg_lora3_rect_k8_s55 (fold 2).
- 17:17 WIB: vjg_lora3_rect_k8_s55 done (0.9029 / 0.9151 alone) → broad with all 3 new LoRAs: hybrid 0.9414 / group
  0.9653 (`submissions/sub_D2_broad.csv`, not submitted: below the +0.003 bar). Durable batch complete; 2-hourly check removed.

## V-JEPA 2.1 ViT-G (largest, 2B, 384) experiments — Colab L4 job `ds4-vj21` (launched 18 Nov ~18:10 WIB)
User request: V-JEPA 2.1 (official facebookresearch/vjepa2 code + `vjepa2_1_vitG_384.pt`), three input variants:
raw video / pose drawn on video ("combined") / raw + pose-only video ("split"); with and without a temporal model.
- Job: `colab/colab_vj21_job.py` (template `colab/colab_vj21_template.py`, builder `scripts/39_make_vj21_bundle.py`).
  Steps: frames → MediaPipe pose for the 16 sampled frames per window (`scripts/38_mp_sample16.py`, isolated pip target)
  → frozen ViT-G features 8 time steps × 4 quadrants × 1664 (`scripts/37_vjepa21_extract.py`) → heads via
  `scripts/24_seq2.py --vsrc vj21 --vj21 {raw|overlay|raw+poseonly}` with `--arch none` (no temporal model),
  `--arch transformer --logits 0`, `--arch transformer --logits 1`; seeds 11, 22. Results printed per run as V21RESULT
  lines, stage by stage (raw → overlay → split), so partial results survive a dying VM.
- L4 chosen over A100 for compute units (~1.9 vs 8.9 units/h); expected ~6–8 h, ~15 units.
- Collect: `compute colab logs ds4-vj21 -n 1000000 | python3 scripts/40_collect_vj21.py` → seq2_results/v21*/ → ensemble with 27.
- Smoke-tested on L40 (random small arch): fixed fp32-RoPE/bf16 attention mismatch (autocast), lazy pose lookup, and
  npz handles shared across loader workers. L40 partial checkpoint download was stopped and deleted (user: don't hog L40).
- Results (19 Nov 03:10 WIB; 2 seeds each, OOF hybrid / group): raw none 0.8324/0.8960, tf_l0 0.8696/0.9035,
  tf_l1 0.9111/0.9378; overlay none 0.8281/0.8889, tf_l0 0.8519/0.8923, tf_l1 0.9054/0.9372. Both below V-JEPA 2
  vjepa+mp transformer (0.9271/0.9585); adding to broad lowers it (0.9414/0.9653 → 0.9388/0.9613). The temporal model
  is still needed. Split stage not run: the job hit its window during pose-only extraction and was killed at 03:09
  (overlay ≈ raw, so the split was unlikely to pay). Token redacted on rx6600, 2-hourly cron removed.

## 3D hand pose (WiLoR) + SeedVR2 super-resolution (19 Nov from 03:00 WIB, L40 GPU0; user request)
Goal: better hand geometry for the temporal model (side-view hands overlap in MediaPipe 2D). Pose enters seq2 only
(`--feats ...,pose --pose NAME`, the spare frame-branch slot), not DINOv3/V-JEPA.
- Licences: WiLoR weights CC BY-NC-ND + MANO non-commercial (used as-is, no fine-tuning); SeedVR2 Apache-2.0.
  Sapiens2 NOT used: its licence forbids "surveillance, including any research or development relating to
  surveillance" and "biometric processing" — exam-cheating detection is too close; user to decide. SAM 3D Body
  (SAM licence, no such clause) waits for the user's Hugging Face access.
- `scripts/41_wilor_extract.py` (env `/tmp/ds4-faris/.venv_wilor`, py3.10, torch 2.5, wilor-mini): 16 sampled frames
  per window, 2 hand slots × 118 (3D MANO joints, cam translation, 2D joints, orientation). Modes: 360 (train+test),
  720 (train, from the original .MOV — upper bound / gate for super-resolution), sr (SeedVR2 crops).
  Out `/tmp/ds4-faris/wilor/wilor{res}_{split}_part{k}.npz`. tmux `ds4-wilor` (360), `ds4-wilor720`
  (spawned decoder workers — forked ones deadlock in the HEVC decoder).
- `scripts/42_pose_feats.py`: 179 per-frame features (scale-free 3D fingertip→other-wrist distances, closest joint pair,
  3D vs 2D wrist distance, depth difference, openness, pinch, root-relative joints, orientation, wrist→nose) →
  `seqdata/pose/<name>_{train,test}.npz` (train-standardised).
- tmux `ds4-poseseq` (`run_pose_seq.sh`): families (5 seeds, transformer) w360_vjepa+mp+pose_tf, w360_vjepa+pose_tf,
  w360_pose_tf, then w720_vjepa+mp+pose_tf, w720_pose_tf (720 test features = 360 placeholders; OOF only = gate).
  Done marker `~/faris/projects/dataslayer-2026/pose_seq_finished.txt`.
- `scripts/43_seedvr2_sr.py` (env `.venv_seedvr`, torch 2.5 + flash-attn 2.7.4; repo `/tmp/ds4-faris/seedvr`, apex
  replaced by `scripts/seedvr_shim`; the released code's gradient checkpointing is a stub → patched): prep 24 HR frames per
  video (9,984) → LoRA r32 (58.8M params) on SeedVR2-3B DiT attn/MLP, one-step x0 latent-L1 vs the real 720p frame,
  2000 steps bs4 per folds3 fold → SR of 384×352 person crops (→768×704) for all 16 frames of every window (train
  windows by their held-out fold's model, test by fold 0) → WiLoR `--res sr` → `wilorsr` → seq2 wsr_* families.
  Off-the-shelf SeedVR2 is ~7 levels too bright (PSNR 24.3 vs bicubic 33.3 on 512² crops) — the fine-tune target.
  tmux `ds4-sr` (`run_sr.sh`), logs `sr_train_f{k}.log`, `sr_infer_*`, marker `sr_finished.txt`.
- Collect: `scp`-free — `ssh ... 'cd /tmp/ds4-faris && tar czf - seq2_runs/w*' | tar xzf - -C seq2_results --strip-components=1`
  then `scripts/27_ensemble2.py` / inline blends vs broad (0.9414 / 0.9653).
- Results (19 Nov 04:30 WIB, OOF hybrid / group, 5 seeds): **w360_vjepa+mp+pose_tf 0.9340 / 0.9705** (best single
  family; vjepa+mp_transformer 0.9271 / 0.9585; fold 3 0.901 → 0.951), w360_vjepa+pose_tf 0.9211 / 0.9489,
  w360_pose_tf 0.8799 / 0.8842. Plain broad + it: 0.9425 / 0.9653 (diluted). `27 broad_wilor` = 0.5 broad + 0.5 WiLoR
  family: 0.9423 / **0.9744**, 16 wrong videos (broad 22). Submitted E1 (`sub_E1_broad_wilor.csv`, user: use today's
  slots on this work): **public 0.9683** (C2 0.9841, B 0.9866) — differs from C2 on 17 windows; OOF and public disagree.
  Final selection stays B + C2 for now.
- SeedVR2 fold 0: PSNR on held-out 512² crops 24.29 (step 0) → 34.42 (500) → 34.84 (1000); bicubic 33.50.
- w720 gate runs failed first time (720 npz ids were object arrays) → fixed in 41/42, relaunched (tmux `ds4-w720`).
- Laptop crashed ~04:00; L40 jobs (tmux) unaffected.
- SAM 3D Body (user got HF access 19 Nov): weights downloaded on the laptop (token stays there) and streamed to
  `/tmp/ds4-faris/sam3d_w`; repo `/tmp/ds4-faris/sam3d_repo`, env `.venv_sam3d`; `scripts/44_sam3d_extract.py` (MHR70 3D
  body + hands, prompt = mp16 window box) → `42_pose_feats.py ... --tr-res sam3d --te-res sam3d` (torso-frame features,
  verified rotation-invariant) → seq2 `--pose sam3d`.
- 720p gate (05:20 WIB; OOF hybrid / group, 5 seeds; results in `seq2_gate/` — test preds are 360p placeholders):
  w720_vjepa+mp+pose_tf 0.9389 / 0.9640 vs w360 0.9340 / 0.9705; w720_pose_tf 0.8897 / 0.8963 vs w360 0.8799 / 0.8842.
  Real 720p frames give at most ~+0.01 on pose-only and nothing on the full model → super-resolution's ceiling is
  small; SeedVR2 run continues because the user asked for it.
- SAM 3D Body extraction (05:20): CPU-bound MHR step (~0.19 s GPU vs ~2-3 s CPU per frame in "full" mode) → 8 frames
  per window, 12 parts. GPU0 is full (SeedVR2 training), so tmux `ds4-sam3d-q` runs parts 0,1,3-6 on GPU1 (4 at a time)
  and 7,9,10,11 on GPU2 (2 at a time); `ds4-sam3d-fix` runs parts 2, 8 on GPU1 and, once all 12 logs show SAM3D_DONE,
  builds `sam3d` features and the s3d_* temporal families. Marker `sam3d_finished.txt` / `sam3d_FAILED.txt`.
  (Killing a runner shell closes its tmux session and kills its workers — never kill a runner to "detach" workers.)
