"""Code-path smoke test of the lora family on faris (tiny training subset). Not part of any campaign."""
import json, os, sys, time
from pathlib import Path
P = "/home/fariselhakim/Faris/projects/dataslayer-2026"
sys.path.insert(0, f"{P}/campaign_prep/source")
os.environ["DS4_SMOKE_MAX_TRAIN"] = "48"
import adapter  # noqa: E402


class Ctx:
    def __init__(self, d):
        self.family = "lora"; self.seed = 11; self.max_steps = 1
        self.params = {"backbone": sys.argv[1], "head": "attn_pool", "target": sys.argv[2], "epochs": 1, "lora_k": 8, "lora_lr": 6e-5,
                       "num_frames": 8, "aux_weight": 0.5, "train_stride": 30, "batch_size": 8, "decode": "hybrid"}
        self.inputs = {"data": f"{P}/campaign_data", "folds": f"{P}/artifacts/folds.csv", "frames": f"{P}/data_frames"}
        self.split = Path(f"{P}/campaign_data/split_screen.json"); self.directory = Path(d); self.directory.mkdir(parents=True, exist_ok=True)
        self.spec = {"resources": {"cpus": 3}}; self.resume_from = None; self.m = []
    def path(self, n): p = self.directory / n; p.parent.mkdir(parents=True, exist_ok=True); return p
    def save_json(self, n, v): self.path(n).write_text(json.dumps(v)); return n
    def model(self, n): self.m.append(n)
    def check_stop(self): pass
    def report(self, s, m): pass


t = time.time(); c = Ctx(sys.argv[3])
res = adapter.run_trial(c); ev = adapter.evaluate(c, res)
print("LORA SMOKE OK", sys.argv[1:3], "score", round(ev["score"], 4), "models", c.m, f"{time.time() - t:.0f}s", flush=True)
