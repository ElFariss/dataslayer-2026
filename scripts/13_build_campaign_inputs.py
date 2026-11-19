"""Build the frozen development inputs for the one-shot campaign (train data only; no test files).

Outputs campaign_data/:
  windows.csv        one row per non-overlapping 1-s train window (6456): ids, subject, fold, labels, sec_idx,
                     motion, and 5-fold OOF logits of earlier models (exp0/exp2a/exp2a_res/exp1/exp2b).
  emb_<bb>.npy       float16 (6456, 2*D) per-window mean of 10 cached frozen DINOv3 frame features (cls ‖ patch-mean).
  split_screen.json  frozen subject -> fold assignment (GroupKFold, 26 subjects 6/5/5/5/5).
  provenance.json    source files and their digests.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.exp0_benchmark_dinov3 import gather_clip_sequences  # noqa: E402

OUT = Path("campaign_data")
OUT.mkdir(exist_ok=True)
R = Path("artifacts/results")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


base = pd.read_csv(R / "exp1_dinov3_lora_oof.csv")
cols = ["clip_id", "video_id", "subject", "fold", "label", "behavior", "behavior_id", "angle", "sec_idx",
        "clip_motion", "start_frame", "end_frame", "total_frames", "frames_dir"]
w = base[cols].sort_values(["video_id", "sec_idx"]).reset_index(drop=True)
assert w.clip_id.is_unique and len(w) == 6456
w["n_secs"] = w.groupby("video_id")["sec_idx"].transform("size")
w["target_h2"] = ((w.label == 1) & (w.sec_idx >= 7)).astype(int)

prov = {}
oofs = {"exp0": "exp0_best_oof.csv", "exp2a": "exp2a_best_oof.csv", "exp2ares": "exp2a_residual_best_oof.csv",
        "exp1": "exp1_dinov3_lora_oof.csv", "exp2b": "exp2b_dinov3_lora_temporal_oof.csv"}
for k, f in oofs.items():
    d = pd.read_csv(R / f).set_index("clip_id")
    assert set(d.index) == set(w.clip_id), k
    assert (d.loc[w.clip_id, "fold"].to_numpy() == w.fold.to_numpy()).all(), f"{k}: fold mismatch"
    w[f"z_{k}"] = logit(d.loc[w.clip_id, "prob"].to_numpy())
    prov[f"oof_{k}"] = {"path": str(R / f), "sha256": sha(R / f)}
w.to_csv(OUT / "windows.csv", index=False)

feats = {"small": "vit_small_patch16_dinov3_lvd1689m__256x448__step3.pt",
         "base": "vit_base_patch16_dinov3_lvd1689m__256x448__step3.pt",
         "large": "vit_large_patch16_dinov3_lvd1689m__256x448__step3.pt",
         "hplus": "vit_huge_plus_patch16_dinov3_lvd1689m__256x448__step3.pt"}
for k, f in feats.items():
    p = Path("artifacts/features") / f
    payload = torch.load(p, map_location="cpu", weights_only=False)
    x = gather_clip_sequences(w, payload, num_frames=10, feature_mode="cls_patch").float().mean(1).numpy().astype(np.float16)
    np.save(OUT / f"emb_{k}.npy", x)
    prov[f"emb_{k}"] = {"source": str(p), "shape": list(x.shape)}
    print(k, x.shape, flush=True)
    del payload

folds = pd.read_csv("artifacts/folds.csv")
subj_fold = folds.groupby("subject")["fold"].first().astype(int).to_dict()
split = {"kind": "group_kfold", "unit": "subject", "n_folds": 5, "subject_fold": subj_fold,
         "source": "artifacts/folds.csv", "source_sha256": sha("artifacts/folds.csv"),
         "note": "Frozen before campaign; same assignment used by all earlier OOF models."}
(OUT / "split_screen.json").write_text(json.dumps(split, indent=2, sort_keys=True))
prov["folds"] = split["source_sha256"]
(OUT / "provenance.json").write_text(json.dumps(prov, indent=2))
print("windows", w.shape, "| target_h2 rate", round(w.target_h2.mean(), 4), "| folds", w.groupby("fold").subject.nunique().to_dict())
