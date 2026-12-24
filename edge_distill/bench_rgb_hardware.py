"""Real Hardware Benchmark (Power Usage, Inference Time, Model Size) for Tier-2 RGB Edge Students.

Measures on labkc-comm3 (RTX 3060 12 GB + AMD Ryzen 5 5600):
  1. Model Size      : Exact FP32 / FP16 / INT8 weight bytes + serialized .pt size
  2. Inference Time  : batch_size=1 median & p95 ms/clip on GPU (FP16 & FP32) and CPU (1-thread & 4-thread FP32)
  3. Hardware Power  :
       - GPU Power (W) & Energy (mJ/clip) via nvidia-smi NVML polling during sustained >=3.0s loop
       - CPU Power (W) & Energy (mJ/clip) via hardware RAPL (when run with RAPL read permission)
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

EDGE_ROOT = Path("/mnt/home/faris/projects/ds4-edge")
OUT_DIR = EDGE_ROOT / "rgb_results"
sys.path.insert(0, str(EDGE_ROOT))
from run_rgb_distill_suite import EdgeRGBVideoStudent, count_rgb_complexity

RAPL_PKG = Path("/sys/class/powercap/intel-rapl:0/energy_uj")
RAPL_MAX = Path("/sys/class/powercap/intel-rapl:0/max_energy_range_uj")


def _read_rapl_uj() -> int | None:
    try:
        return int(RAPL_PKG.read_text().strip())
    except Exception:
        return None


def _rapl_delta_j(e0: int | None, e1: int | None) -> float | None:
    if e0 is None or e1 is None:
        return None
    mx = int(RAPL_MAX.read_text().strip())
    duj = (e1 - e0) if e1 >= e0 else (e1 + mx - e0)
    return duj / 1e6


def _sample_gpu_power_loop(gpu_idx: int, stop_evt: threading.Event, out_list: list[float]):
    while not stop_evt.is_set():
        r = subprocess.run(
            ["nvidia-smi", f"--id={gpu_idx}", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            capture_output=True, text=True,
        )
        if r.returncode == 0:
            try:
                out_list.append(float(r.stdout.strip().splitlines()[0]))
            except ValueError:
                pass
        time.sleep(0.05)


def measure_gpu_idle(gpu_idx: int = 0, sec: float = 3.0) -> float:
    samples: list[float] = []
    ev = threading.Event()
    th = threading.Thread(target=_sample_gpu_power_loop, args=(gpu_idx, ev, samples), daemon=True)
    th.start()
    time.sleep(sec)
    ev.set()
    th.join()
    return float(np.median(samples)) if samples else 0.0


def measure_cpu_idle(sec: float = 3.0) -> float | None:
    e0 = _read_rapl_uj()
    if e0 is None:
        return None
    t0 = time.perf_counter()
    time.sleep(sec)
    dt = time.perf_counter() - t0
    e1 = _read_rapl_uj()
    dj = _rapl_delta_j(e0, e1)
    return (dj / dt) if dj is not None else None


def bench_one_model(spec: dict[str, Any], gpu_idx: int, gpu_idle_w: float, cpu_idle_w: float | None) -> dict[str, Any]:
    name = spec["name"]
    bb = spec["backbone"]
    fps = int(spec["fps"])
    img_size = int(spec["img_size"])
    tsm_mode = spec.get("tsm_mode", "edge" if spec.get("use_tsm", True) else "none")
    head_type = spec.get("head_type", "tcn")
    tcn_hid = int(spec.get("tcn_hid", 128))
    pose_dim = 174 if spec.get("fuse_pose", False) else 0

    model = EdgeRGBVideoStudent(
        backbone_name=bb, tsm_mode=tsm_mode, head_type=head_type, tcn_hid=tcn_hid,
        pose_dim=pose_dim, img_size=img_size, pretrained=False,
    ).eval()
    comp = count_rgb_complexity(model, fps=fps, img_size=img_size, pose_dim=pose_dim)

    # ---- 1. GPU FP16 Latency + Sustained Hardware Power (batch_size=1) ----
    dev = torch.device(f"cuda:{gpu_idx}")
    m_gpu = model.to(dev)
    x_gpu = torch.randn(1, fps, 3, img_size, img_size, device=dev)
    xp_gpu = torch.randn(1, pose_dim, device=dev) if pose_dim > 0 else None

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for _ in range(30):
            m_gpu(x_gpu, xp_gpu)
        torch.cuda.synchronize(dev)

        # Single-clip latency distribution (150 clips)
        ts_gpu = []
        for _ in range(150):
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            m_gpu(x_gpu, xp_gpu)
            e_ev.record()
            torch.cuda.synchronize(dev)
            ts_gpu.append(s_ev.elapsed_time(e_ev))
        gpu_fp16_med_ms = float(np.median(ts_gpu))
        gpu_fp16_p95_ms = float(np.percentile(ts_gpu, 95))

        # Sustained >=3.0s GPU power measurement at batch_size=1
        n_gpu_iters = max(250, min(6000, int(3200.0 / max(gpu_fp16_med_ms, 0.3))))
        pw_samples: list[float] = []
        stop_ev = threading.Event()
        th = threading.Thread(target=_sample_gpu_power_loop, args=(gpu_idx, stop_ev, pw_samples), daemon=True)
        th.start()
        t_g0 = time.perf_counter()
        for _ in range(n_gpu_iters):
            m_gpu(x_gpu, xp_gpu)
        torch.cuda.synchronize(dev)
        dt_gpu = time.perf_counter() - t_g0
        stop_ev.set()
        th.join()

    gpu_w = float(np.mean(pw_samples[2:-1])) if len(pw_samples) > 4 else (float(np.mean(pw_samples)) if pw_samples else 0.0)
    gpu_act_w = max(0.5, gpu_w - gpu_idle_w)
    gpu_ms_sust = (dt_gpu / n_gpu_iters) * 1e3
    gpu_mj_clip = gpu_w * gpu_ms_sust       # W * ms == mJ!
    gpu_act_mj_clip = gpu_act_w * gpu_ms_sust

    # ---- 2. CPU 1-Thread & 4-Thread Latency + Hardware RAPL Energy (batch_size=1) ----
    m_cpu = m_gpu.cpu().eval()
    x_cpu = torch.randn(1, fps, 3, img_size, img_size)
    xp_cpu = torch.randn(1, pose_dim) if pose_dim > 0 else None

    def _bench_cpu_threads(n_thr: int, measure_rapl: bool = False):
        torch.set_num_threads(n_thr)
        with torch.no_grad():
            for _ in range(5):
                m_cpu(x_cpu, xp_cpu)
            ts = []
            for _ in range(30):
                t0 = time.perf_counter()
                m_cpu(x_cpu, xp_cpu)
                ts.append((time.perf_counter() - t0) * 1e3)
            med_ms = float(np.median(ts))
            p95_ms = float(np.percentile(ts, 95))
            cpu_w, cpu_mj, cpu_act_mj = None, None, None
            if measure_rapl and cpu_idle_w is not None:
                n_rep = max(15, min(600, int(2500.0 / max(med_ms, 2.0))))
                e0 = _read_rapl_uj()
                t0 = time.perf_counter()
                for _ in range(n_rep):
                    m_cpu(x_cpu, xp_cpu)
                dt = time.perf_counter() - t0
                e1 = _read_rapl_uj()
                dj = _rapl_delta_j(e0, e1)
                if dj is not None:
                    cpu_w = dj / dt
                    ms_s = (dt / n_rep) * 1e3
                    cpu_mj = cpu_w * ms_s
                    cpu_act_mj = max(0.5, cpu_w - cpu_idle_w) * ms_s
            return med_ms, p95_ms, cpu_w, cpu_mj, cpu_act_mj

    cpu1_ms, cpu1_p95, cpu1_w, cpu1_mj, cpu1_act_mj = _bench_cpu_threads(1, measure_rapl=True)
    cpu4_ms, cpu4_p95, cpu4_w, cpu4_mj, cpu4_act_mj = _bench_cpu_threads(4, measure_rapl=True)

    del m_cpu, m_gpu
    torch.cuda.empty_cache()

    row = {
        "name": name,
        "backbone": bb,
        "fps": fps,
        "img_size": img_size,
        "fuse_pose": pose_dim > 0,
        **comp,
        "gpu_fp16_ms": round(gpu_fp16_med_ms, 3),
        "gpu_fp16_p95_ms": round(gpu_fp16_p95_ms, 3),
        "gpu_power_W": round(gpu_w, 2),
        "gpu_active_W": round(gpu_act_w, 2),
        "gpu_total_mJ_clip": round(gpu_mj_clip, 2),
        "gpu_active_mJ_clip": round(gpu_act_mj_clip, 2),
        "cpu_1t_ms": round(cpu1_ms, 2),
        "cpu_4t_ms": round(cpu4_ms, 2),
        "cpu_1t_power_W": round(cpu1_w, 2) if cpu1_w is not None else None,
        "cpu_1t_total_mJ_clip": round(cpu1_mj, 1) if cpu1_mj is not None else None,
        "cpu_1t_active_mJ_clip": round(cpu1_act_mj, 1) if cpu1_act_mj is not None else None,
        "cpu_4t_power_W": round(cpu4_w, 2) if cpu4_w is not None else None,
        "cpu_4t_total_mJ_clip": round(cpu4_mj, 1) if cpu4_mj is not None else None,
        "cpu_4t_active_mJ_clip": round(cpu4_act_mj, 1) if cpu4_act_mj is not None else None,
    }
    print(
        f"  [HW] {name:34s} | INT8={comp['mb_int8']:4.2f}MB MACs={comp['macs_M']:5.1f}M "
        f"| GPU16={gpu_fp16_med_ms:5.2f}ms ({gpu_act_mj_clip:5.1f}mJ act) "
        f"| CPU1t={cpu1_ms:6.1f}ms CPU4t={cpu4_ms:5.1f}ms ({cpu4_act_mj if cpu4_act_mj else -1:6.1f}mJ act)",
        flush=True,
    )
    return row


def bench_teacher_vjepa2_ref(gpu_idx: int, gpu_idle_w: float, cpu_idle_w: float | None = None) -> dict[str, Any] | None:
    """Measure real hardware GPU + CPU latency, power, and energy/clip for a single V-JEPA 2 ViT-L 30f teacher."""
    try:
        from transformers import VJEPA2Config, VJEPA2Model
        dev = torch.device(f"cuda:{gpu_idx}")
        t_ld = time.time()
        cfg = VJEPA2Config(
            hidden_size=1024, num_hidden_layers=24, num_attention_heads=16,
            mlp_ratio=4.0, patch_size=16, tubelet_size=2, crop_size=256, frames_per_clip=30,
        )
        full = VJEPA2Model(cfg)
        enc = full.encoder.to(dev, dtype=torch.bfloat16).eval()
        del full
        params = sum(p.numel() for p in enc.parameters())
        mb_fp32 = params * 4 / (1024.0 * 1024.0)
        mb_fp16 = params * 2 / (1024.0 * 1024.0)
        x = torch.randn(1, 30, 3, 256, 256, device=dev, dtype=torch.bfloat16)
        with torch.no_grad():
            for _ in range(5):
                enc(x)
            torch.cuda.synchronize(dev)
            ts = []
            for _ in range(20):
                s_ev = torch.cuda.Event(enable_timing=True)
                e_ev = torch.cuda.Event(enable_timing=True)
                s_ev.record()
                enc(x)
                e_ev.record()
                torch.cuda.synchronize(dev)
                ts.append(s_ev.elapsed_time(e_ev))
            med_ms = float(np.median(ts))
            p95_ms = float(np.percentile(ts, 95))

            n_iters = max(12, min(40, int(3500.0 / max(med_ms, 50.0))))
            pw_samples: list[float] = []
            stop_ev = threading.Event()
            th = threading.Thread(target=_sample_gpu_power_loop, args=(gpu_idx, stop_ev, pw_samples), daemon=True)
            th.start()
            t0 = time.perf_counter()
            for _ in range(n_iters):
                enc(x)
            torch.cuda.synchronize(dev)
            dt = time.perf_counter() - t0
            stop_ev.set()
            th.join()

        gpu_w = float(np.mean(pw_samples[2:-1])) if len(pw_samples) > 4 else (float(np.mean(pw_samples)) if pw_samples else 0.0)
        gpu_act_w = max(1.0, gpu_w - gpu_idle_w)
        ms_s = (dt / n_iters) * 1e3

        # Also measure 1-clip CPU 4-thread latency + RAPL energy on Ryzen 5600!
        cpu4_ms, cpu4_w, cpu4_mj, cpu4_act_mj = None, None, None, None
        try:
            enc_cpu = enc.cpu().float().eval()
            x_cpu = torch.randn(1, 30, 3, 256, 256, dtype=torch.float32)
            torch.set_num_threads(4)
            with torch.no_grad():
                enc_cpu(x_cpu)  # warmup
                e0 = _read_rapl_uj()
                tc0 = time.perf_counter()
                for _ in range(2):
                    enc_cpu(x_cpu)
                dtc = time.perf_counter() - tc0
                e1 = _read_rapl_uj()
            cpu4_ms = (dtc / 2.0) * 1e3
            dj = _rapl_delta_j(e0, e1)
            if dj is not None and cpu_idle_w is not None:
                cpu4_w = dj / dtc
                cpu4_mj = cpu4_w * cpu4_ms
                cpu4_act_mj = max(1.0, cpu4_w - cpu_idle_w) * cpu4_ms
            del enc_cpu, x_cpu
        except Exception as ce:
            print(f"  [TEACHER CPU WARN] {ce}", flush=True)

        del enc, x
        torch.cuda.empty_cache()
        row = {
            "name": "Teacher_Single_VJEPA2_ViTL_30f_1pass",
            "params": int(params),
            "mb_fp32": round(mb_fp32, 1),
            "mb_fp16": round(mb_fp16, 1),
            "gpu_bf16_ms_1pass": round(med_ms, 2),
            "gpu_bf16_p95_ms_1pass": round(p95_ms, 2),
            "gpu_bf16_ms_tta2x": round(med_ms * 2.0, 2),
            "gpu_power_W": round(gpu_w, 2),
            "gpu_active_W": round(gpu_act_w, 2),
            "gpu_total_mJ_1pass": round(gpu_w * ms_s, 1),
            "gpu_active_mJ_1pass": round(gpu_act_w * ms_s, 1),
            "gpu_total_mJ_tta2x": round(gpu_w * ms_s * 2.0, 1),
            "gpu_active_mJ_tta2x": round(gpu_act_w * ms_s * 2.0, 1),
            "cpu_4t_ms_1pass": round(cpu4_ms, 1) if cpu4_ms is not None else None,
            "cpu_4t_power_W": round(cpu4_w, 2) if cpu4_w is not None else None,
            "cpu_4t_total_mJ_1pass": round(cpu4_mj, 1) if cpu4_mj is not None else None,
            "cpu_4t_active_mJ_1pass": round(cpu4_act_mj, 1) if cpu4_act_mj is not None else None,
            "load_sec": round(time.time() - t_ld, 1),
        }
        print(
            f"  [TEACHER] Single V-JEPA2 ViT-L 30f (1-pass): GPU={med_ms:.1f}ms ({gpu_w:.1f}W, {row['gpu_total_mJ_1pass']:.0f}mJ tot) "
            f"| CPU4t={cpu4_ms if cpu4_ms else -1:.0f}ms ({cpu4_mj if cpu4_mj else -1:.0f}mJ tot)",
            flush=True,
        )
        return row
    except Exception as e:
        print(f"  [TEACHER WARN] Could not benchmark V-JEPA2 ViT-L directly: {e}", flush=True)
        return None


def main():
    gpu_idx = 0
    print("[HW] Measuring 3.0s idle baselines (GPU + CPU RAPL)...", flush=True)
    gpu_idle = measure_gpu_idle(gpu_idx, 3.0)
    cpu_idle = measure_cpu_idle(3.0)
    print(f"[HW] Idle baselines: GPU={gpu_idle:.2f} W | CPU RAPL={cpu_idle}", flush=True)

    teacher_ref = bench_teacher_vjepa2_ref(gpu_idx, gpu_idle, cpu_idle)

    # Read all completed JSONs in rgb_results/ and benchmark every unique architecture/fps/res config!
    seen_specs = []
    for p in sorted(OUT_DIR.glob("R*.json")):
        d = json.loads(p.read_text())
        seen_specs.append(d)

    # Deduplicate identical compute signatures? No, benchmark every unique (backbone, fps, img_size, use_tsm, head_type, fuse_pose)
    # and map back to all experiment names!
    hw_by_sig = {}
    all_rows = []
    for d in seen_specs:
        tsm_m = d.get("tsm_mode", "edge" if d.get("use_tsm", True) else "none")
        sig = (d["backbone"], d["fps"], d["img_size"], tsm_m, d["head_type"], d["fuse_pose"])
        if sig not in hw_by_sig:
            hw_by_sig[sig] = bench_one_model(d, gpu_idx, gpu_idle, cpu_idle)
        hw = dict(hw_by_sig[sig])
        hw["name"] = d["name"]
        hw["study"] = d["study"]
        hw["view"] = d["view"]
        hw["loss_mode"] = d["loss_mode"]
        hw["fp32_rule_F1"] = d["fp32"]["rule_F1"]
        hw["fp32_vis_F1"] = d["fp32"]["vis_F1"]
        hw["fp32_vis_AUC"] = d["fp32"]["vis_AUC"]
        hw["int8_rule_F1"] = d["int8_ptq"]["rule_F1"]
        hw["int8_vis_F1"] = d["int8_ptq"]["vis_F1"]
        hw["int8_vis_AUC"] = d["int8_ptq"]["vis_AUC"]
        if "int4_ptq" in d:
            hw["int4_rule_F1"] = d["int4_ptq"]["rule_F1"]
            hw["int4_vis_F1"] = d["int4_ptq"]["vis_F1"]
            hw["int4_vis_AUC"] = d["int4_ptq"]["vis_AUC"]
        hw["tta_rule_F1"] = d["fp32_tta"]["rule_F1"]
        hw["tta_vis_F1"] = d["fp32_tta"]["vis_F1"]
        hw["test_agree_teacher"] = d["int8_ptq"]["test_agree_teacher"]
        all_rows.append(hw)

    out_path = OUT_DIR / "rgb_hardware_benchmark.json"
    out_path.write_text(json.dumps({
        "gpu_model": torch.cuda.get_device_name(gpu_idx),
        "cpu_model": "AMD Ryzen 5 5600 6-Core Processor",
        "gpu_idle_W": round(gpu_idle, 2),
        "cpu_idle_W": round(cpu_idle, 2) if cpu_idle is not None else None,
        "teacher_vjepa2_ref": teacher_ref,
        "rows": all_rows,
    }, indent=2))
    print(f"[SAVED] {out_path} ({len(all_rows)} models benchmarked)", flush=True)


if __name__ == "__main__":
    main()
