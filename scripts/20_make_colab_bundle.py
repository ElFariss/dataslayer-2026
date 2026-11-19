"""Build the self-contained Colab job file colab/colab_lora_job.py (template + embedded code/metadata payload).

Payload: src/*.py, scripts/17_vjepa_lora.py, scripts/19_dino_lora.py, artifacts/folds.csv and campaign_data/windows.csv
(reduced columns) with `fold` = a fixed 3-fold subject split (`fold5` keeps the original 5-fold id). Also writes
artifacts/folds3.csv (subject -> fold3) for later ensembling. No credentials and no images are embedded.
"""
from __future__ import annotations

import base64
import io
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent.parent
f = pd.read_csv(P / "artifacts/folds.csv")
subs = sorted(f.subject.unique(), key=lambda s: int(s.split("_")[1]))
perm = np.random.default_rng(2026).permutation(len(subs))
fold3 = {subs[j]: i % 3 for i, j in enumerate(perm)}
pd.DataFrame({"subject": list(fold3), "fold3": list(fold3.values())}).to_csv(P / "artifacts/folds3.csv", index=False)
f["fold5"] = f.fold
f["fold"] = f.subject.map(fold3)
w = pd.read_csv(P / "campaign_data/windows.csv")
w = w[["clip_id", "video_id", "subject", "fold", "label", "behavior_id", "angle", "sec_idx", "target_h2"]].copy()
w["fold5"] = w.fold
w["fold"] = w.subject.map(fold3)
print("fold3 subjects", pd.Series(fold3).value_counts().sort_index().to_dict(), "videos", f.groupby("fold").size().to_dict())

buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tar:
    def add_bytes(name, data):
        ti = tarfile.TarInfo(name)
        ti.size = len(data)
        tar.addfile(ti, io.BytesIO(data))
    for p in sorted((P / "src").glob("*.py")):
        add_bytes(f"src/{p.name}", p.read_bytes())
    for s in ("17_vjepa_lora.py", "19_dino_lora.py"):
        add_bytes(f"scripts/{s}", (P / "scripts" / s).read_bytes())
    add_bytes("artifacts/folds.csv", f.to_csv(index=False).encode())
    add_bytes("campaign_data/windows.csv", w.to_csv(index=False).encode())
payload = base64.b64encode(buf.getvalue()).decode()
tmpl = (P / "colab/colab_lora_template.py").read_text()
out = P / "colab/colab_lora_job.py"
out.write_text(tmpl.replace("__PAYLOAD__", payload))
print(out, f"{out.stat().st_size/1e6:.2f} MB")
