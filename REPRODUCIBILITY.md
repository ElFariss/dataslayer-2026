# Reproducing the Data Slayer 4.0 ensemble

The [executed report](notebook/DataSlayer4_TembokRatapanReborn.ipynb) can be read directly on GitHub. Running it requires the team's external model package. A fresh clone excludes competition data, component predictions, checkpoints and submission files.

## Inputs

Put the trusted package in `datasets/model_package/` or set `DS4_MODEL_DIR` to its absolute path. The notebook loads NumPy archives with pickle enabled. Use only files from a trusted source.

```text
model_package/
├── labels/
│   ├── windows.csv
│   ├── test_ids.csv
│   ├── manual_labels.csv
│   └── auto_b7_gap1.csv
├── component_predictions/<run>/
│   ├── oof_probs9.npz
│   └── test_probs9.npz
├── code/clean_pipeline/compliance.py
├── reference/reference_submission_public0.9031.csv
└── stacker/
    ├── lgbm_stack_fold{fold}.txt
    └── scaler_fold{fold}.npz
```

Section 6.1 defines the 37 run names in `FAM`. Each run supplies nine probabilities per training window keyed by `clip_id` and per test clip keyed by `id`. Section 9 uses the reference CSV only after prediction, to compare labels. It also checks the compliance module. The saved stacker files enable comparison against the packaged models and are required when skipping stacker retraining.

## Run from the repository root

The original report used Python 3.14.8 on Linux. The six numerical and plotting libraries are pinned to the recorded versions.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export DS4_MODEL_DIR="$PWD/datasets/model_package"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
jupyter lab notebook/DataSlayer4_TembokRatapanReborn.ipynb
```

Select the environment above and run all cells in order. Leave `RUN_RETRAIN_STACKER = True` and `RUN_COMPONENT_INFERENCE = False`. This CPU path retrains five LightGBM models from stored predictions. The original video models require separate GPU training and the original data. Section 12 describes that workflow.

## Verify the result

The kernel writes `outputs/` under its working directory, normally `notebook/`. Expect a stacker directory, `final_config.json` and `submission_final.csv`. Section 9 checks the schema, IDs, binary labels, validation scores, threshold, guard functions and agreement with the reference.

| Check | Expected result |
| --- | --- |
| Training windows / test IDs | 6,456 / 1,515 |
| Rule / manual out-of-fold Macro-F1 | 0.8783 / 0.9055 |
| Threshold | 0.3735058375659293 |
| Labels differing from the reference | 0 |

From the kernel working directory, run `sha256sum outputs/submission_final.csv`. The original Linux CSV has SHA-256 `059930b5c89add07fa655e81be5a25d60037f07ac2361f0b74dda0fcb08be55c`. Line endings can change the byte hash even if the labels agree.
