# EDA (development data only) — 2026-11-17

Data: `campaign_data/windows.csv` (built by `scripts/13_build_campaign_inputs.py`) — 6456 non-overlapping 1-s windows from
416 train videos (26 subjects × 16 videos; 2 angles × 8 behaviours; 4 normal + 4 cheat behaviours). Test labels never used.

- Video length: 13–18 windows (212 videos have 15, 147 have 16).
- Balance: 208 normal / 208 cheat videos; 104 of each per angle. Window target `target_h2` (cheat AND sec≥7) rate 0.278;
  per fold 0.273–0.287.
- Folds (frozen GroupKFold by subject, from earlier work): 96/80/80/80/80 videos, 6/5/5/5/5 subjects.
- Motion (median frame-diff) jumps at sec 7–8 for cheat videos (0.36 → 0.49/0.51) and only mildly for normal (0.38 → 0.43):
  the scripted action starts ~sec 7 in both classes.
- Colour domain: every front video is 10-bit HLG, every side video SDR; extracted train-front frames and test-front frames
  have matching brightness/saturation (0.718/0.104 vs 0.703/0.119) → no material colour shift.
- Test structure (unlabelled, rule-permitted inspection): 1515 windows chain into ~100 source videos via frame continuity;
  per-chain P(cheat) rises at chain pos 7–8 like train sec_idx → chain positions are absolute seconds.
- Earlier OOF models under the campaign target (macro-F1 over all windows):
  exp1 window 0.702 / fixed hybrid (k=7, t=0, onset 7) 0.873; exp2b 0.703 / 0.885; mean(exp1, exp2b) hybrid 0.892;
  frozen exp2a_res 0.602 / 0.820. Per-fold hybrid spread for exp2b: 0.814–0.920.
- Error concentration (exp2b video accuracy, active seconds): Repeated_Peeking 0.56, Checking_Smartwatch 0.67,
  Looking_Around 0.71, Writing_Answers 0.75; vs ≥0.96 for Looking_Under_the_Desk, Reading_Hidden_Notes, Using_Smartwatch,
  Thinking. The hard pairs differ by multi-second frequency/duration, motivating cross-second models.
- Known OOF caveats: exp0/exp2a frozen heads used validation-fold early stopping; exp1/exp2b kept the best epoch by
  validation active log-loss → their OOF logits are mildly optimistic, and as stacking features they are not strictly
  cross-fitted (a training-row OOF logit came from a model that saw the outer validation fold).
