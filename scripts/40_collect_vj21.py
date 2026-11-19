"""Collect V21RESULT lines of the Colab V-JEPA 2.1 job into seq2_results/<name>/{oof.csv,test_probs.csv,result.json}
(the layout scripts/27_ensemble2.py reads) and print a comparison table.
Usage: compute colab logs ds4-vj21 -n 1000000 | python3 scripts/40_collect_vj21.py
"""
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent.parent
w = pd.read_csv(P / "campaign_data/windows.csv")
te = pd.read_csv(P / "stage_l40/test_ids.csv").iloc[:, 0]
rows = []
for line in sys.stdin:
    if not line.startswith("V21RESULT "):
        continue
    _, name, b64 = line.strip().split(" ", 2)
    z = np.load(io.BytesIO(base64.b64decode(b64)))
    d = P / "seq2_results" / name
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"clip_id": w.clip_id, "prob": z["oof"]}).to_csv(d / "oof.csv", index=False)
    pd.DataFrame({"id": te, "prob": z["test"]}).to_csv(d / "test_probs.csv", index=False)
    res = json.loads(str(z["result"]))
    (d / "result.json").write_text(json.dumps(res))
    rows.append({"run": name, "hybrid@0": round(res["f1_hybrid_0"], 4), "window": round(res["f1_window"], 4)})
print(pd.DataFrame(rows).to_string(index=False) if rows else "no V21RESULT lines yet")
