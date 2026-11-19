"""Probe: are test sequences drawn from training subjects/videos? Cosine NN of test frames vs train frames."""
import sys

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(2)
feat_path = sys.argv[1] if len(sys.argv) > 1 else "artifacts/features/vit_base_patch16_dinov3_lvd1689m__256x448__step3.pt"
d = torch.load(feat_path, map_location="cpu", weights_only=False)
tr = torch.nn.functional.normalize(torch.cat([d["train_cls"], d["train_patch"]], 1).float(), dim=1)
te = torch.nn.functional.normalize(torch.cat([d["test_cls"], d["test_patch"]], 2).float(), dim=2)  # (N,10,D)

vs = d["video_slices"]
keys = list(vs.keys())
print("video_slices example:", keys[0], vs[keys[0]])
vid_of = np.empty(tr.shape[0], dtype=object)
for k, s in vs.items():
    a, b = s[0], s[0] + s[1]
    vid_of[a:b] = str(k)
meta = pd.read_csv("artifacts/train_metadata.csv")
meta["key"] = meta["subject"] + "/" + meta["angle"] + "_" + meta["behavior"]
print("meta key ex:", meta["key"].iloc[0], "| vid key ex:", vid_of[0])

def subj(k):
    parts = str(k).split("_")
    return "subject_" + parts[2]

subj_of = np.array([subj(k) for k in vid_of])
lab_of = np.array([1 if str(k).startswith("cheat") else 0 for k in vid_of])

# Test -> train NN (mean over 10 frames of max sim)
te_flat = te.reshape(-1, te.shape[-1])
mx_l, idx_l = [], []
for c in range(0, te_flat.shape[0], 500):
    m_, i_ = (te_flat[c:c + 500] @ tr.T).max(1)
    mx_l.append(m_); idx_l.append(i_)
mx, idx = torch.cat(mx_l), torch.cat(idx_l)
mx = mx.reshape(te.shape[0], te.shape[1]).numpy()
idx = idx.reshape(te.shape[0], te.shape[1]).numpy()
print("TEST->TRAIN max-sim per frame: mean=%.4f p10=%.4f p50=%.4f p90=%.4f" % (mx.mean(), *np.percentile(mx, [10, 50, 90])))
# vote video per test seq
from collections import Counter
maj_vid, agree = [], []
for i in range(te.shape[0]):
    c = Counter(vid_of[idx[i]])
    v, n = c.most_common(1)[0]
    maj_vid.append(v); agree.append(n / te.shape[1])
agree = np.array(agree)
print("frames agreeing on same NN video: mean=%.3f frac(all10)=%.3f" % (agree.mean(), (agree == 1).mean()))
print("distinct matched subjects:", len(set(subj(v) for v in maj_vid)))

# Baseline: train frames of subject s -> NN among OTHER subjects, and same subject other videos
rng = np.random.default_rng(0)
samp = rng.choice(tr.shape[0], 1500, replace=False)
cross, same_subj_other_vid = [], []
for j, r in enumerate(samp):
    row = tr[r] @ tr.T
    m_other = torch.from_numpy(subj_of != subj_of[r])
    m_ssov = torch.from_numpy((subj_of == subj_of[r]) & (vid_of != vid_of[r]))
    cross.append(row[m_other].max().item())
    same_subj_other_vid.append(row[m_ssov].max().item())
print("TRAIN cross-subject NN sim: mean=%.4f p10=%.4f p50=%.4f p90=%.4f" % (np.mean(cross), *np.percentile(cross, [10, 50, 90])))
print("TRAIN same-subject other-video NN sim: mean=%.4f p50=%.4f" % (np.mean(same_subj_other_vid), np.median(same_subj_other_vid)))

knn_lab = np.array([lab_of[np.where(vid_of == v)[0][0]] for v in maj_vid])
out = pd.DataFrame({"id": d["test_ids"], "nn_video": maj_vid, "nn_agree": agree, "nn_sim": mx.mean(1), "knn_label": knn_lab})
out.to_csv("artifacts/results/test_nn_probe.csv", index=False)
print("kNN label counts:", out["knn_label"].value_counts().to_dict())
print(out.head(8).to_string())
