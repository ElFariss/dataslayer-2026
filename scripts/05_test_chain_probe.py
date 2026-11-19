"""Probe: can test 1-s windows be chained into source videos via frame continuity (last frame of A ~ first frame of B)?"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

root = Path.home() / ".cache/kagglehub/competitions/data-slayer-4/test"
ids = pd.read_csv(Path.home() / ".cache/kagglehub/competitions/data-slayer-4/sample_submission.csv")["id"].tolist()


def thumb(p: Path) -> np.ndarray:
    im = Image.open(p).convert("L")
    im.draft("L", (160, 90))
    return np.asarray(im.resize((64, 36), Image.BILINEAR), dtype=np.float32) / 255.0


first, last, f2, l2 = [], [], [], []
for sid in ids:
    fr = sorted((root / sid).glob("*.jpg"))
    first.append(thumb(fr[0]).ravel()); last.append(thumb(fr[-1]).ravel())
    f2.append(thumb(fr[1]).ravel()); l2.append(thumb(fr[-2]).ravel())
first, last, f2, l2 = map(np.stack, (first, last, f2, l2))
np.savez_compressed("artifacts/test_thumbs.npz", first=first, last=last, f2=f2, l2=l2, ids=np.array(ids))

def d2(a, b):
    return (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T

intra = np.sqrt(np.maximum(((l2 - last) ** 2).sum(1), 0) / first.shape[1])  # adjacent frames inside same window
D = np.sqrt(np.maximum(d2(last, first), 0) / first.shape[1])  # last(A) -> first(B)
np.fill_diagonal(D, np.inf)
best = D.min(1)
arg = D.argmin(1)
print("intra-window adjacent-frame RMSE: p50=%.4f p90=%.4f p99=%.4f" % tuple(np.percentile(intra, [50, 90, 99])))
print("last(A)->first(B) best RMSE: p10=%.4f p50=%.4f p90=%.4f" % tuple(np.percentile(best, [10, 50, 90])))
srt = np.sort(D, 1)
print("ratio best/second: p50=%.3f" % np.median(srt[:, 0] / srt[:, 1]))
thr = np.percentile(intra, 99) * 1.5
print("links under thr=%.4f: %d / %d" % (thr, (best < thr).sum(), len(ids)))
# How many incoming duplicates?
lk = arg[best < thr]
print("unique targets among links:", len(set(lk.tolist())))
# ids: are linked pairs consecutive ids?
idn = np.arange(len(ids))
print("frac links to id+1:", np.mean(arg[best < thr] == idn[best < thr] + 1))
