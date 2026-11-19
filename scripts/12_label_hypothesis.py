"""Simulate LB F1 of submission rules under alternative test-labelling hypotheses, using exp1 OOF."""
import numpy as np, pandas as pd
from sklearn.metrics import f1_score


def F(y, p):
    return f1_score(y, p, average="macro")


lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
o = pd.read_csv("artifacts/results/exp1_dinov3_lora_oof.csv"); o["z"] = lg(o.prob)
vs = o[o.sec_idx >= 7].groupby("video_id").z.mean()
o["vid"] = o.video_id.map((vs >= -0.2).astype(int)); o["win"] = (o.prob >= 0.5).astype(int)
for start in [6, 7, 8]:
    y = np.where((o.label == 1) & (o.sec_idx < start), 0, o.label)
    print(f"H2 (cheat intro sec<{start} labeled 0): vid={F(y, o.vid):.3f} win={F(y, o.win):.3f} hybrid={F(y, np.where(o.sec_idx >= start, o.vid, 0)):.3f}")
y1 = o.label
print(f"H1 (per-video labels): vid={F(y1, o.vid):.3f} win={F(y1, o.win):.3f} hybrid={F(y1, np.where(o.sec_idx >= 7, o.vid, 0)):.3f}")
print("H1 vid per fold:", {f: round(F(d.label, d.vid), 3) for f, d in o.groupby("fold")})
