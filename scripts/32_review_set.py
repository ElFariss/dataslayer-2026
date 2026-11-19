"""Review index for the C2 recipe on validation (OOF): one row per training video with the true label/behaviour, the
group-decoded prediction, the video score (mean ensemble logit over sec>=7) and its rank inside its subject+angle group.
Writes review/C2_oof_index.csv. Folder layout used for the review copies: review/C2_oof/predicted_{cheat,normal}/
TRUE-{cheat,normal}__{behaviour}__{subject}_{angle}[__WRONG].{MOV|mp4}"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
P = Path(__file__).resolve().parent.parent
sys.argv = ["27"]
src = (P / "scripts/27_ensemble2.py").read_text().split('print("members')[0]
g = {"__file__": str(P / "scripts/27_ensemble2.py"), "__name__": "rev"}; exec(compile(src, "e", "exec"), g)
M, w = g["M"], g["w"]
ms = ["s2:vjepa+mp_tf_e60", "s2:vjepa+mp_transformer", "s2:bl_vjepa+mp_tf", "s2:rk1_vjepa+mp_tf",
      "vjg", "vjgr", "dino7b", "exp1", "exp2b", "lora:vjg_lora3_sq_k12_s33"]
z = np.mean([M[m][0] for m in ms], 0)
sec, vid = w.sec_idx.to_numpy(), w.video_id.to_numpy()
vs = pd.Series(z[sec >= 7]).groupby(vid[sec >= 7]).mean()
v = w.groupby("video_id").agg(label=("label", "first"), behavior=("behavior", "first"), subject=("subject", "first"),
                              angle=("angle", "first"), fold=("fold", "first"), seconds=("sec_idx", "size")).join(vs.rename("score"))
v["rank_in_group"] = v.groupby(["subject", "angle"]).score.rank(ascending=False, method="first").astype(int)
v["pred"] = (v.rank_in_group <= 4).astype(int)
v["wrong"] = v.pred != v.label
f = pd.read_csv(P / "artifacts/folds.csv").set_index("video_id")
v["source_rel"] = [p.split("data-slayer-4/", 1)[1] for p in f.loc[v.index, "path"]]
lab = {0: "normal", 1: "cheat"}
v["folder"] = ["predicted_" + lab[p] for p in v.pred]
v["file"] = [f"TRUE-{lab[l]}__{b}__{s}_{a}" + ("__WRONG" if wr else "") for l, b, s, a, wr in zip(v.label, v.behavior, v.subject, v.angle, v.wrong)]
out = P / "review"; out.mkdir(exist_ok=True)
v.reset_index().round(3).to_csv(out / "C2_oof_index.csv", index=False)
print(v.groupby(["folder", "wrong"]).size().to_string())
