# Tembok Ratapan Reborn — Data Slayer 4.0

![One second to decide. A training clip passes through pose estimation, person and hand crops, video features and the final classifier.](assets/pipeline-overview.gif)

## Achievement

**2nd place · Machine Learning Competition · Data Slayer 4.0 · Telkom University Purwokerto, 2026**

Aditya Akbar, Dionisius Seraf Saputra and Muhammad Faris El Hakim represented Universitas Brawijaya in *Honest Score, Equal Chance — Exam Cheating Detection*.

<p align="center">
  <a href="assets/dataslayer-2026-certificate-aditya-akbar.png"><img src="assets/dataslayer-2026-certificate-aditya-akbar.png" alt="Data Slayer 4.0 winner certificate awarded to Aditya Akbar" width="32%"></a>
  <a href="assets/dataslayer-2026-certificate-dionisius-seraf-saputra.png"><img src="assets/dataslayer-2026-certificate-dionisius-seraf-saputra.png" alt="Data Slayer 4.0 winner certificate awarded to Dionisius Seraf Saputra" width="32%"></a>
  <a href="assets/dataslayer-2026-certificate.png"><img src="assets/dataslayer-2026-certificate.png" alt="Data Slayer 4.0 winner certificate awarded to Muhammad Faris El Hakim" width="32%"></a>
</p>

## Abstract

Can a one-second clip distinguish a student checking the time from one using a smartwatch to cheat? The hand movement can look nearly identical. Our system combines a view of the whole person with a closer view of the hands and a record of how the body moves over 30 frames.

The hardest part of training was deciding **when the action starts**. A video labelled as cheating often begins with several seconds of ordinary behaviour. We aligned labels to one-second windows, trained models to distinguish nine behavioural states and combined their probabilities into one binary decision. The final submission scored **0.9031 Macro-F1 on the public leaderboard**.

[Read the executed technical report in Indonesian](notebook/DataSlayer4_TembokRatapanReborn.ipynb) · [Reproduce the final ensemble](REPRODUCIBILITY.md)

## Edge distillation

After the competition, we tested how much of the 37-run ensemble a smaller model could learn. The teacher supplies a probability for each of nine behaviours. This gives the student more information than a single binary decision, especially when two movements look alike.

For the same eight-frame ConvNeXt-Atto, manual labels alone yielded **0.7131** Macro-F1. Binary distillation reached **0.7321**, and hybrid nine-class distillation reached **0.8315**. All three scores use manual annotations on five subject-grouped training folds.

| Model | Input | Estimated weight size | Validation Macro-F1 |
| --- | --- | ---: | ---: |
| Reconstructed teacher | Full competition pipeline | ~14 GB | 0.9057 |
| Swin3D-T + S3D + ConvNeXt-Femto, INT4 | Sparse RGB person crops | 20.11 MB | **0.8809** |
| Swin3D-T, INT8 | 10 person crops | 27.03 MB | 0.8767 |
| NanoHybrid, C99 with INT8 weights | 10 pose samples and summary statistics | 16.35 KB | 0.7626 |

The INT4 trio retained **97.3%** of the reconstructed teacher’s validation Macro-F1. The C99 classifier ran in **21.9 µs** per clip on one Intel Core i5-12450H thread, excluding pose extraction. These are follow-up experiments. The public leaderboard result belongs to the original ensemble.

[Distillation report](edge_distill/EDGE_DISTILLATION_REPORT.md) · [Training code and C99 example](edge_distill/) · [Benchmark CSV](edge_distill/results/unified_pareto_table.csv)

![Model size, latency and energy across pose and RGB students](edge_distill/figures/fig1_unified_pareto_size_latency_energy.png)

## Problem setting

| Quantity | Value |
| --- | --- |
| Training recordings | 416 videos from 26 people performing 8 behaviours, each filmed from the front and side |
| Training examples | 6,456 one-second windows |
| Test examples | 1,515 independent clips from 6 unseen people |
| Input per decision | All 30 frames of one clip, batch size 1 |
| Output | One label per ID, 0 for normal and 1 for cheating |
| Evaluation | Macro-F1, the mean of the two class F1 scores |

Each test clip stands alone. The model receives no neighbouring clips, and the decision threshold stays fixed across the test set.

## When does the label change?

Across 208 training videos labelled as cheating, the median action onset was seven seconds. Assigning the video label to every window taught the classifier to flag ordinary behaviour before the action began. In the baseline experiment, switching to a seven-second onset rule raised Macro-F1 from **0.592 to 0.719**.

We used the rule as a reproducible evaluation target and compared it with manual window annotations. The component models also used an alternative set of labels derived from out-of-fold predictions. The nine-class representation separates four ordinary behaviours, four active cheating behaviours and a pre-onset or transition state.

## Method

![Pose-guided multi-view ensemble from 30 input frames to one binary prediction](assets/model-pipeline.jpg)

We average nine-class probabilities within each family before combining families. This lets the 20 motion models contribute a total of 5% to the raw blend, while the five manually supervised person models carry 35%.

| Model family | Runs | Raw blend weight |
| --- | ---: | ---: |
| V-JEPA 2 person crops, top 8 blocks, manual labels | 5 | 35% |
| V-JEPA 2 person crops, top 8 blocks, automatic labels | 3 | 18% |
| Person crops with temporal convolution, top 4 blocks | 3 | 12% |
| Hand crops, top 4 or 8 blocks | 3 | 15% |
| Joint feature probes | 3 | 15% |
| Multimodal temporal convolution and GRU | 20 | 5% |

A second model, LightGBM, learns from 54 log probabilities per clip (six families × nine classes). The final score combines **70% raw blend and 30% LightGBM**. We classify a clip as positive when its score reaches **0.373506**. This threshold comes from the quantile of training out-of-fold scores that matches the 27.83% positive rate under the timing rule.

## Validation and results

All windows and camera views of a person stay together in one of five folds. We fit the stacker on four folds of component predictions and score the fifth. The threshold is selected on the pooled training predictions, so these scores describe development performance. They do not estimate performance on a separately held-out threshold selection set.

| Evaluation target | Macro-F1 | ROC AUC |
| --- | ---: | ---: |
| Training folds, seven-second rule | 0.8783 | 0.9410 |
| Training folds, manual annotations | 0.9055 | 0.9797 |
| Public leaderboard | **0.9031** | — |

The manual and rule scores evaluate the same predictions against different labels. Their difference shows how much the definition of an active window matters.

### Public leaderboard progression

| Submission | Macro-F1 |
| --- | ---: |
| Six families with Platt calibration and simplex weights | 0.8501 |
| 54 runs with the same calibration strategy | 0.8604 |
| Raw probabilities with a training-prior threshold | 0.8918 |
| 32 runs with LightGBM stacking | 0.8977 |
| Final 37-run ensemble | **0.9031** |

The largest improvement in this sequence came when we changed both calibration and threshold selection. The submissions do not isolate the contribution of each change.

## Error analysis and limitations

Under the timing rule, front-view Macro-F1 reached 0.8866 and side-view Macro-F1 reached 0.8703. Scores across individuals ranged from 0.7875 to 0.9436. Repeated peeking was particularly difficult because a single second may contain only one glance. A clip-level prediction cannot establish intent or justify disciplinary action on its own.

## Reproducing the technical report

The [executed notebook](notebook/DataSlayer4_TembokRatapanReborn.ipynb) includes exploratory analysis, validation, error breakdowns and submission checks. The [reproduction guide](REPRODUCIBILITY.md) lists the required external files, [Python dependencies](requirements.txt) and expected checksum. The [datasets directory](datasets/) is reserved for local inputs. The [assets directory](assets/) contains the walkthrough, architecture diagram and team certificates.
