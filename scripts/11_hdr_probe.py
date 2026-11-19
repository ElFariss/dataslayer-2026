from pathlib import Path
import numpy as np, pandas as pd, av
from PIL import Image
meta = pd.read_csv("artifacts/train_metadata.csv")
rows = []
for r in meta.itertuples():
    c = av.open(r.path); cc = c.streams.video[0].codec_context
    rows.append({"subject": r.subject, "angle": r.angle, "behavior": r.behavior, "label": r.label, "trc": int(cc.color_trc), "pix": cc.pix_fmt,
                 "dir": f"data_frames/train/{r.label_name}/{r.subject}/{r.angle}_{r.behavior}"})
    c.close()
d = pd.DataFrame(rows); d.to_csv("artifacts/train_color_meta.csv", index=False)
print(d.groupby(["trc", "pix"]).size())
print("HLG by subject:", d[d.trc == 18].groupby("subject").size().to_dict())
print("HLG by angle:", d[d.trc == 18].groupby("angle").size().to_dict(), "| by label:", d[d.trc == 18].groupby("label").size().to_dict())
def st(dirs, n=150):
    rng = np.random.default_rng(0); fs = []
    for x in dirs: fs += sorted(Path(x).glob("*.jpg"))[::40]
    fs = [fs[i] for i in rng.choice(len(fs), min(n, len(fs)), replace=False)]
    a = np.array([[ (im := np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) / 255).mean(), im.std(),
                    np.asarray(Image.open(f).convert("HSV"), dtype=np.float32)[..., 1].mean() / 255] for f in fs])
    return a.mean(0).round(3)
print("HLG-train  mean/std/sat:", st(d[d.trc == 18].dir)); print("SDR-train  mean/std/sat:", st(d[d.trc != 18].dir))
