"""Probe train-vs-test pixel domain shift (HDR/colour/orientation) and source video colour metadata."""
from pathlib import Path
import numpy as np, pandas as pd, av
from PIL import Image
root = Path.home() / ".cache/kagglehub/competitions/data-slayer-4"
meta = pd.read_csv("artifacts/train_metadata.csv")
for p in meta.path.iloc[[0, 100, 300]]:
    c = av.open(p); s = c.streams.video[0]; cc = s.codec_context
    print(Path(p).name, "pix", cc.pix_fmt, "trc", getattr(cc, "color_trc", None), "prim", getattr(cc, "color_primaries", None),
          "space", getattr(cc, "colorspace", None), "range", getattr(cc, "color_range", None), "meta", dict(s.metadata))
    c.close()
def stats(paths):
    a = []
    for p in paths:
        im = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255
        hsv = np.asarray(Image.open(p).convert("HSV"), dtype=np.float32) / 255
        a.append([im.mean(), im.std(), np.percentile(im, 1), np.percentile(im, 99), hsv[..., 1].mean(), im.shape[0], im.shape[1]])
    return np.array(a)
rng = np.random.default_rng(0)
tr = sorted(Path("data_frames/train").rglob("*.jpg")); tr = [tr[i] for i in rng.choice(len(tr), 300, replace=False)]
te = sorted((root / "test").rglob("*.jpg")); te = [te[i] for i in rng.choice(len(te), 300, replace=False)]
for n, s in [("train", stats(tr)), ("test", stats(te))]:
    print(f"{n:5s} mean={s[:,0].mean():.3f} std={s[:,1].mean():.3f} p1={s[:,2].mean():.3f} p99={s[:,3].mean():.3f} sat={s[:,4].mean():.3f} HxW={set(map(tuple, s[:,5:7].astype(int)))}")
