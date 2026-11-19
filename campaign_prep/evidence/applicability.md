# Applicability table — campaign ds4-seq-01

| Area | Included | Omitted / reason |
|---|---|---|
| Data | subject-grouped 5-fold OOF; target from video label + second index; motion feature | no extra data (rule 8 bans external data); test windows used only for later inference, not in this campaign |
| Preprocessing | fold-local embedding standardisation (seq); 256x448 16:9 frames, hflip aug (lora) | colour/HDR normalisation omitted: EDA shows train-front and test-front frames already match |
| Representations | frozen DINOv3 S/B/L/H+ per-second embeddings (cls ‖ patch-mean, 10-frame mean); earlier OOF logits; motion; LoRA-tuned features | optical flow / pose keypoints omitted: not cached, extraction + validation would not fit the 16 h window alongside GPU LoRA runs (future work) |
| Selection | input-group toggles (emb, logits, motion, pos) | wrapper feature selection omitted (small data, high selection bias) |
| Methods | trivial/structural/rule baselines, logreg, LightGBM, GRU/BiGRU, Transformer, TCN, deep-sets MLP, LoRA ViT-L/H+ | V-JEPA2 omitted (fold-0 run crashed on /dev/shm earlier and is untested); VLM zero-shot omitted (needs external weights download not yet approved; separate pilot) |
| Training | BCE + aux video / behaviour losses, label smoothing, crop/noise aug, cosine LR, ASHA on epochs | k-fold early stopping on validation omitted deliberately (final-epoch / fixed-fidelity evaluation avoids validation leakage) |
| Combinations | stacking over earlier OOF logits (not nested — limitation) | learned blends of campaign trials are left to research-analyzer (nested cross-fitting needed) |
| Infrastructure | 1 A100 (exclusive GPU jobs), 4 vCPU / 16 GiB cgroup on faris; CPU families 1 CPU each | Colab: no data channel to faris for the 13 GB frame store / campaign artifacts; adit: login rejected (credentials) — both left for a later campaign |
