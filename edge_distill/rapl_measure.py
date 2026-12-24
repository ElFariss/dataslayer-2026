"""Measure REAL hardware CPU Package & Core power (W) and energy (uJ/clip) via Intel RAPL.

Must be run with read access to /sys/class/powercap/intel-rapl:0/energy_uj (e.g., via sudo).
Also measures pure-C kinematic extraction & PyTorch single-thread baseline power for direct comparison.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

EDGE_DIR = Path(__file__).resolve().parent
WORK_DIR = EDGE_DIR / "work"
RES_DIR = EDGE_DIR / "results"

PKG_PATH = Path("/sys/class/powercap/intel-rapl:0/energy_uj")
CORE_PATH = Path("/sys/class/powercap/intel-rapl:0:0/energy_uj")
MAX_PKG = int(Path("/sys/class/powercap/intel-rapl:0/max_energy_range_uj").read_text().strip())
MAX_CORE = int(Path("/sys/class/powercap/intel-rapl:0:0/max_energy_range_uj").read_text().strip())


def read_rapl() -> tuple[int, int]:
    return int(PKG_PATH.read_text().strip()), int(CORE_PATH.read_text().strip())


def rapl_delta(e0: int, e1: int, max_range: int) -> int:
    return (e1 - e0) if e1 >= e0 else (e1 + max_range - e0)


def measure_idle(sec: float = 4.0) -> tuple[float, float]:
    p0, c0 = read_rapl()
    t0 = time.perf_counter()
    time.sleep(sec)
    dt = time.perf_counter() - t0
    p1, c1 = read_rapl()
    dp_j = rapl_delta(p0, p1, MAX_PKG) / 1e6
    dc_j = rapl_delta(c0, c1, MAX_CORE) / 1e6
    return dp_j / dt, dc_j / dt


def main():
    manifest = json.load(open(WORK_DIR / "rapl_manifest.json"))
    df_pre = pd.read_csv(RES_DIR / "hardware_benchmark_pre_rapl.csv")

    # Measure idle baseline before and after
    print("[RAPL] Measuring 4.0s pre-run idle power baseline...", flush=True)
    idle_pkg_1, idle_core_1 = measure_idle(4.0)
    print(f"[RAPL] Idle baseline #1: pkg={idle_pkg_1:.3f} W, core={idle_core_1:.3f} W", flush=True)

    rapl_rows = {}
    for item in manifest:
        nm = item["name"]
        bp = item["bin"]
        iters = int(item["iters"])
        # Warmup briefly
        subprocess.run(["taskset", "-c", "0", bp, "5000", "0"], capture_output=True, check=True)
        p0, c0 = read_rapl()
        t0 = time.perf_counter()
        res = subprocess.run(["taskset", "-c", "0", bp, str(iters), "0"], capture_output=True, text=True, check=True)
        dt_wall = time.perf_counter() - t0
        p1, c1 = read_rapl()

        dt_inner = float(res.stdout.strip().split()[0])
        dp_uj = rapl_delta(p0, p1, MAX_PKG)
        dc_uj = rapl_delta(c0, c1, MAX_CORE)
        pkg_w = (dp_uj / 1e6) / dt_wall
        core_w = (dc_uj / 1e6) / dt_wall
        us_clip = (dt_inner / iters) * 1e6
        # Total energy per clip (uJ) scaled to exact inner inference window
        pkg_uj_clip = (pkg_w * us_clip)  # W * us == uJ!
        core_uj_clip = (core_w * us_clip)
        rapl_rows[nm] = {
            "rapl_pkg_W": round(pkg_w, 3),
            "rapl_core_W": round(core_w, 3),
            "rapl_us_clip": round(us_clip, 4),
            "pkg_uJ_clip": round(pkg_uj_clip, 4),
            "core_uJ_clip": round(core_uj_clip, 4),
            "iters_measured": iters,
            "wall_sec": round(dt_wall, 3),
        }
        print(
            f"  [RAPL] {nm:34s} | {us_clip:7.3f} us | Pkg={pkg_w:5.2f}W ({pkg_uj_clip:7.2f} uJ/clip) | Core={core_w:5.2f}W ({core_uj_clip:6.2f} uJ/clip)",
            flush=True,
        )

    # Also measure PyTorch single-thread power on a representative student (NanoHybrid-c16 @ 6fps) for runtime overhead comparison!
    print("[RAPL] Measuring PyTorch FP32 single-thread dispatch energy (D_NanoHybrid_c16_h24_p48_6fps_KD)...", flush=True)
    pt_cmd = [
        "taskset", "-c", "0", sys.executable, "-c",
        "import torch, time; torch.set_num_threads(1); "
        "import sys; sys.path.insert(0, 'edge_distill'); from models import NanoHybrid; "
        "m = NanoHybrid(48, 384, ch=16, depth=2, stat_hidden=24).fold_bn().eval(); "
        "xs = torch.randn(1, 6, 48); xt = torch.randn(1, 384); "
        "[m(xs, xt) for _ in range(100)]; "
        "t0 = time.perf_counter(); "
        "[m(xs, xt) for _ in range(8000)]; "
        "print(time.perf_counter() - t0)"
    ]
    p0, c0 = read_rapl()
    t0 = time.perf_counter()
    r_pt = subprocess.run(pt_cmd, capture_output=True, text=True, check=True)
    dt_wall = time.perf_counter() - t0
    p1, c1 = read_rapl()
    dt_pt = float(r_pt.stdout.strip().splitlines()[-1])
    pt_pkg_w = (rapl_delta(p0, p1, MAX_PKG) / 1e6) / dt_wall
    pt_core_w = (rapl_delta(c0, c1, MAX_CORE) / 1e6) / dt_wall
    pt_us = (dt_pt / 8000.0) * 1e6
    pt_pkg_uj = pt_pkg_w * pt_us
    pt_core_uj = pt_core_w * pt_us
    print(f"  [RAPL PyTorch-FP32] NanoHybrid-c16 | {pt_us:7.1f} us | Pkg={pt_pkg_w:5.2f}W ({pt_pkg_uj:8.1f} uJ/clip) | Core={pt_core_w:5.2f}W ({pt_core_uj:7.1f} uJ/clip)", flush=True)

    # Measure post-run idle baseline
    print("[RAPL] Measuring 4.0s post-run idle power baseline...", flush=True)
    idle_pkg_2, idle_core_2 = measure_idle(4.0)
    idle_pkg = 0.5 * (idle_pkg_1 + idle_pkg_2)
    idle_core = 0.5 * (idle_core_1 + idle_core_2)
    print(f"[RAPL] Average idle baseline: pkg={idle_pkg:.3f} W, core={idle_core:.3f} W", flush=True)

    # Merge into hardware_benchmark.csv
    for col in ("rapl_pkg_W", "rapl_core_W", "active_pkg_W", "active_core_W", "pkg_uJ_clip", "core_uJ_clip", "active_pkg_uJ_clip", "clips_per_joule_pkg"):
        df_pre[col] = np.nan

    for idx, row in df_pre.iterrows():
        nm = row["name"]
        if nm in rapl_rows:
            rr = rapl_rows[nm]
            act_pkg_w = max(0.05, rr["rapl_pkg_W"] - idle_pkg)
            act_core_w = max(0.05, rr["rapl_core_W"] - idle_core)
            act_pkg_uj = act_pkg_w * rr["rapl_us_clip"]
            df_pre.loc[idx, "rapl_pkg_W"] = rr["rapl_pkg_W"]
            df_pre.loc[idx, "rapl_core_W"] = rr["rapl_core_W"]
            df_pre.loc[idx, "active_pkg_W"] = round(act_pkg_w, 3)
            df_pre.loc[idx, "active_core_W"] = round(act_core_w, 3)
            df_pre.loc[idx, "pkg_uJ_clip"] = rr["pkg_uJ_clip"]
            df_pre.loc[idx, "core_uJ_clip"] = rr["core_uJ_clip"]
            df_pre.loc[idx, "active_pkg_uJ_clip"] = round(act_pkg_uj, 4)
            df_pre.loc[idx, "clips_per_joule_pkg"] = round(1e6 / max(rr["pkg_uJ_clip"], 1e-6), 1)

    df_pre.to_csv(RES_DIR / "hardware_benchmark.csv", index=False)

    meta_out = {
        "cpu_model": "12th Gen Intel(R) Core(TM) i5-12450H",
        "idle_pkg_W": round(idle_pkg, 3),
        "idle_core_W": round(idle_core, 3),
        "pytorch_fp32_ref_nanohybrid16": {
            "us_per_clip": round(pt_us, 2),
            "pkg_W": round(pt_pkg_w, 3),
            "core_W": round(pt_core_w, 3),
            "pkg_uJ_clip": round(pt_pkg_uj, 2),
            "core_uJ_clip": round(pt_core_uj, 2),
        },
    }
    with open(RES_DIR / "rapl_hardware_meta.json", "w") as f:
        json.dump(meta_out, f, indent=2)
    print(f"[SAVED] {RES_DIR / 'hardware_benchmark.csv'} & rapl_hardware_meta.json", flush=True)


if __name__ == "__main__":
    main()
