"""Sweep cross-second sequence models (campaign `seq` family code, unchanged) on frozen V-JEPA 2 ViT-g features.

Usage: 15_vjepa_seq_sweep.py SHARD NSHARDS   (runs configs i with i % NSHARDS == SHARD; resumable — skips finished runs)
Data dir vjepa_data/ holds copies of campaign windows.csv / split_screen.json plus emb_<name>.npy files:
  emb_hplus (control, copied from campaign_data), emb_vjg_sq384, emb_vjg_rect, emb_hplus_vjg (hplus ‖ vjg_sq384).
Same 5-fold subject split and metric (pooled macro-F1 on target_h2) as campaign ds4-seq-01. Not part of the campaign.
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
P = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P / "campaign_prep/source"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ds4.common import decode, macro_f1, score_oof  # noqa: E402
from ds4.seq import run_seq  # noqa: E402

D = P / "vjepa_data"
RUNS = P / "vjepa_runs"
BASE = {"emb": "hplus", "logits": "lora_mean", "motion": False, "pos": "onehot", "arch": "bigru", "hidden": 64, "layers": 1,
        "dropout": 0.3, "input_dropout": 0.2, "lr": 0.001, "wd": 0.001, "target": "h2", "aux_video": 0.5, "aux_beh": 0.3,
        "crop_aug": True, "noise": 0.0, "decode": "hybrid"}


class Ctx:
    def __init__(self, name, params, seed, epochs):
        self.family, self.params, self.seed, self.max_steps = "seq", params, seed, epochs
        self.inputs = {"data": str(D)}
        self.directory = RUNS / name
        self.directory.mkdir(parents=True, exist_ok=True)
        self.spec = {"resources": {"cpus": 1}}
        self.curve = []

    def path(self, n):
        return self.directory / n

    def save_json(self, n, v):
        self.path(n).write_text(json.dumps(v))
        return n

    def model(self, n):
        pass

    def check_stop(self):
        pass

    def report(self, s, m):
        self.curve.append(round(float(m), 4))


def configs():
    out = []
    for emb, logits, arch, hidden, seed in itertools.product(
            ["vjg_sq384", "vjg_rect", "hplus_vjg", "hplus"], ["none", "lora_mean"], ["bigru", "transformer"], [64, 128], [11, 22]):
        name = f"{emb}__{logits}__{arch}__h{hidden}__s{seed}"
        out.append((name, {**BASE, "emb": emb, "logits": logits, "arch": arch, "hidden": hidden}, seed))
    return out


def main():
    shard, nsh = int(sys.argv[1]), int(sys.argv[2])
    w = pd.read_csv(D / "windows.csv")
    y = w.target_h2.to_numpy()
    RUNS.mkdir(exist_ok=True)
    for i, (name, params, seed) in enumerate(configs()):
        if i % nsh != shard or (RUNS / name / "result.json").exists():
            continue
        t0 = time.time()
        ctx = Ctx(name, params, seed, epochs=40)
        run_seq(ctx, w)
        oof = pd.read_csv(ctx.path("oof.csv"))
        rule = json.loads(ctx.path("decode.json").read_text())
        rule.pop("target_onset", None)
        ev = score_oof(w, oof, rule)
        prob = oof.set_index("clip_id").loc[w.clip_id].prob.to_numpy()
        res = {"name": name, "params": params, "seed": seed, "score_hybrid": ev["score"], "fold_std": ev.get("fold_std"),
               "score_window": macro_f1(y, decode(w, prob, {"decode": "window", "wthr": 0.5})),
               "curve": ctx.curve, "seconds": time.time() - t0}
        ctx.save_json("result.json", res)
        print(json.dumps({k: res[k] for k in ("name", "score_hybrid", "score_window", "seconds")}), flush=True)


if __name__ == "__main__":
    main()
