"""Rebuild Colab LoRA outputs from a job log: FOLDRESULT/FILERESULT lines -> colab_results/<tag>/.

Usage: compute colab logs JOB -n 100000 | python scripts/21_collect_colab.py
Smoke-run tags (*_smoke) are skipped. Prints a per-tag summary (folds present, OOF coverage).
"""
import base64
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "colab_results"
got = {}
for line in sys.stdin:
    parts = line.strip().split(" ")
    if len(parts) != 4 or parts[0] not in ("FOLDRESULT", "FILERESULT") or parts[1].endswith("_smoke"):
        continue
    kind, tag, key, b64 = parts
    d = OUT / tag
    d.mkdir(parents=True, exist_ok=True)
    name = f"fold{key}.npz" if kind == "FOLDRESULT" else key
    (d / name).write_bytes(base64.b64decode(b64))
    got.setdefault(tag, []).append(name)
for tag, names in got.items():
    n = 0
    for nm in names:
        if nm.endswith(".npz"):
            n += len(np.load(OUT / tag / nm)["va_ids"])
    print(tag, sorted(names), "oof windows", n)
if not got:
    print("no results in log yet")
