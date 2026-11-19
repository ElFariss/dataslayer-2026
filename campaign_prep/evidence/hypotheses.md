# Hypotheses — campaign ds4-seq-01 (target: macro-F1, cheat & sec>=7)

| ID | Rationale | Family | Control | Changed factors | Evaluation | Cost | Interpretation limits |
|---|---|---|---|---|---|---|---|
| H0 | Reference decodes of existing OOF logits; trivial/structural baselines | rule | `rule_zero`, `after7` | source model set, decode rule (window / hybrid k,t,onset) | pooled OOF macro-F1 | seconds | selects on the same folds; OOF logits optimistic (epoch selection on val) |
| H1 | Multi-second behaviours (peeking frequency, watch-use duration) need cross-second context (R1, R3; EDA error concentration) | seq | `arch=mlp` (order-free deep-sets) and emb-only bigru pilot | arch {bigru,gru,transformer,tcn,mlp}, hidden, layers, dropout, lr, wd | pooled OOF macro-F1, ASHA on epochs | 1–4 CPU-min | matched only via anchors; random search otherwise |
| H2 | Per-second labelling with onset learned from data beats fixed onset rules | seq, stack | rule hybrid (fixed onset 7) | per-second target, position encodings {onehot, scalar, none}, aux video/behaviour losses | same | same | target itself fixes onset at 7 (proxy) |
| H3 | Frozen DINOv3 size matters for sequence models; bigger embeddings carry finer hand/head cues (R2) | seq | emb=base | emb {small, base, large, hplus, none} | same | same | emb=none + logits isolates logit-only stacking |
| H4 | LoRA fine-tuning with the campaign target (all seconds, onset-aware labels) improves window evidence over the video-label sec>=6 recipe (exp1/exp2b) | lora | `video_sec6` anchor (exp2b-like) | target {video_sec6, h2_all, h2_sec4}, head, backbone, epochs, lora_k, lr, frames | pooled OOF macro-F1 with fixed hybrid/window decode | 1–2.5 GPU-h | few trials; final-epoch OOF (cleaner than exp1/exp2b) |
| H5 | Stacking earlier OOF logits with temporal neighbours, video aggregates and motion yields a calibrated per-second classifier | stack | logreg on lora_mean | model {logreg, lgbm}, features (motion, video aggregates), decode | same | <1 CPU-min | not nested; optimistic |

Anchors (explicit configurations) are declared in `campaign-input.json`; ablation groups: `seq_arch` (control mlp),
`seq_emb` (control base), `lora_target` (control video_sec6).
