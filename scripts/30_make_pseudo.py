"""Pseudo-labels from the 'broad' ensemble (scripts/27): train windows = OOF group decode (true subject+angle groups; used
only for the transductive simulation), test windows = the group-decoded test submission. Output artifacts/pseudo_{train,test}.csv."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
P = Path(__file__).resolve().parent.parent
sys.argv = ["27"]
src = (P / "scripts/27_ensemble2.py").read_text().split('print("members')[0]
g = {"__file__": str(P / "scripts/27_ensemble2.py"), "__name__": "pseudo"}; exec(compile(src, "e", "exec"), g)
M, w = g["M"], g["w"]
FAMS = ["s2:vjepa+mp_tf_e60", "s2:vjepa+mp_transformer", "s2:bl_vjepa+mp_tf", "s2:rk1_vjepa+mp_tf"]
z = np.mean([M[m][0] for m in FAMS + ["vjg", "vjgr", "dino7b", "exp1", "exp2b"]], 0)
sec, vid = w.sec_idx.to_numpy(), w.video_id.to_numpy()
vs = pd.Series(z[sec >= 7]).groupby(vid[sec >= 7]).mean()
vm = w.groupby("video_id").agg(subject=("subject", "first"), angle=("angle", "first")).join(vs.rename("s"))
r = vm.groupby(["subject", "angle"]).s.rank(ascending=False, method="first")
lab = ((pd.Series(vid).map(r <= 4).to_numpy()) & (sec >= 7)).astype(int)
pd.DataFrame({"clip_id": w.clip_id, "label": lab}).to_csv(P / "artifacts/pseudo_train.csv", index=False)
t = pd.read_csv(P / sys_arg) if (sys_arg := "submissions/sub_C1_broad.csv") else None
t.to_csv(P / "artifacts/pseudo_test.csv", index=False)
print("train pseudo acc vs target_h2", (lab == w.target_h2.to_numpy()).mean().round(4), "| test positives", int(t.label.sum()))
