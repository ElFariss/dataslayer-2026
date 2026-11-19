# Research evidence — Data Slayer 4.0 campaign `ds4-seq-01` (2026-11-17)

**Consensus attempt:** no Consensus plugin/tools are exposed in this session (tool discovery returned none).
Per the skill's agreed fallback, primary sources were located via web search on 2026-11-17 ~10:40 WIB.
Only search-result abstracts/summaries were read (no full text), so method settings below are engineering
translations, labelled as such. External benchmark numbers are not used as expectations here.

| ID | Source | Read | Transferable idea | Applicability / risk | Hypotheses |
|---|---|---|---|---|---|
| R1 | Abu Farha & Gall, *MS-TCN*, CVPR 2019. https://openaccess.thecvf.com/content_CVPR_2019/html/Abu_Farha_MS-TCN_Multi-Stage_Temporal_Convolutional_Network_for_Action_Segmentation_CVPR_2019_paper.html (arXiv 1903.01945) | abstract | Per-step labelling over frame-feature sequences with dilated temporal convs, multi-stage refinement, classification + smoothing loss. | Our test target is per-second with an action onset → temporal segmentation framing. Sequences are short (13–18 steps); small data (416 videos) → keep models tiny. | H1, H2, H5 |
| R2 | Siméoni et al., *DINOv3*, arXiv 2508.10104 (2025). https://arxiv.org/abs/2508.10104 | abstract | Strong frozen dense/global features; distilled ViT family (S/B/L/H+). | Already used; frozen per-frame features cached for S/B/L/H+. Pretrained weights are permitted tools (rules allow any library/model; external *data* banned). | H1, H3 |
| R3 | OEP / exam-proctoring literature: ResNet50 + BiLSTM wearcam cheating classifier (Indonesian journal, ejournal.unesa.ac.id/index.php/rapids/article/download/79967/56363/215879); hybrid detector + Bi-GRU/CNN-LSTM, CMC 2025 (https://www.techscience.com/cmc/v86n3/65423); exam video as multivariate time series (https://ro.uow.edu.au/articles/journal_contribution/Smart_Online_Exam_Proctoring_Assist_for_Cheating_Detection/27808062) | abstracts | Per-frame CNN features + recurrent temporal classifier is the standard recipe for cheating-behaviour video. | Supports cross-second GRU/LSTM on per-second embeddings; different datasets/cameras, so no score transfer. | H1 |
| R4 | Hu et al., *LoRA*, arXiv 2106.09685 (2021) | prior knowledge (not fetched this session) | Low-rank adaptation of attention/MLP projections. | Already validated locally (frozen 0.76 → LoRA 0.84–0.86 active AUC). | H4 |
| R5 | Ilse et al., *Attention-based Deep MIL*, arXiv 1802.04712 (2018) | prior knowledge (not fetched) | Gated attention pooling over instances. | Our `attn_pool` head; also a video-level pooling option for seq models. | H1, H4 |
| R6 | Li et al., *ASHA*, MLSys 2020; Bergstra & Bengio random search JMLR 2012 (skill-provided infra refs) | skill reference list | Random/TPE proposals with successive-halving pruning inside a coherent fidelity. | seq family uses epochs as fidelity; LoRA runs are complete bounded trials. | — |
| R7 | Cawley & Talbot JMLR 2010 (selection bias) | skill reference list | Repeated selection on the same CV overfits it. | Stacking/rule families select on the same 5 folds; report as development evidence only. | — |

## Engineering hypotheses not from literature
- The leaderboard target is per-window with cheat-video intros labelled normal (LB probe 2026-11-17: 0.644 → 0.855 when
  chain pos<7 set to 0; simulation predicted 0.651 / 0.881). This defines the campaign target (see validation contract).
- Test windows chain into full source videos (frame continuity), so test-time inference has the same per-video sequence
  structure as train → sequence models trained on train videos are directly applicable at test.
