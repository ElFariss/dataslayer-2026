"""Export Pareto champion students to zero-dependency C99 INT8/branch code & run hardware benchmarks.

Measures the exact 3 target edge metrics for every champion:
  1. Model Size      : Exact FP32/FP16/INT8/INT4 weight bytes + compiled C99 (.text + .rodata) bytes
  2. Inference Time  : Single-core (batch_size=1) latency in microseconds (PyTorch FP32, C99 -O3, C99 -march=native)
  3. Power & Energy  : Real hardware Intel RAPL Package-0 & Core power (W) and energy (uJ/clip)

Also verifies numerical parity between Python INT8/GBDT and compiled C99 binaries on 64 real test clips.
"""
from __future__ import annotations

import json
import os
import pickle
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

EDGE_DIR = Path(__file__).resolve().parent
ART_DIR = EDGE_DIR / "artifacts"
WORK_DIR = EDGE_DIR / "work"
RES_DIR = EDGE_DIR / "results"
C99_DIR = EDGE_DIR / "exported_c99"
C99_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(EDGE_DIR))
from models import (
    NanoBiGRU,
    NanoDSTCN,
    NanoHybrid,
    PicoLinear,
    PicoMLP,
    apply_ptq_weights,
    build_clip_stats,
    quantize_tensor_per_channel,
    subsample_fps,
)


def _c_ident(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]", "_", name)


def _fmt_c_array_i8(arr: np.ndarray, name: str) -> str:
    flat = arr.astype(np.int8).ravel()
    chunks = [", ".join(str(int(v)) for v in flat[i : i + 24]) for i in range(0, len(flat), 24)]
    body = ",\n    ".join(chunks)
    return f"static const int8_t {name}[{len(flat)}] = {{\n    {body}\n}};\n"


def _fmt_c_array_f32(arr: np.ndarray, name: str) -> str:
    flat = arr.astype(np.float32).ravel()
    chunks = [", ".join(f"{float(v):.7e}f" for v in flat[i : i + 8]) for i in range(0, len(flat), 8)]
    body = ",\n    ".join(chunks)
    return f"static const float {name}[{len(flat)}] = {{\n    {body}\n}};\n"


def _fold_standardizer_linear(w: np.ndarray, b: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fold x_norm = (x - mu)/sd into W @ x_norm + b -> W' @ x + b' (zero runtime norm overhead!)."""
    mu_1d = mu.reshape(-1).astype(np.float32)
    sd_1d = sd.reshape(-1).astype(np.float32)
    w_new = w / sd_1d[None, :]
    b_new = b - (w_new @ mu_1d)
    return w_new.astype(np.float32), b_new.astype(np.float32)


def _fold_standardizer_conv1x1(w: np.ndarray, b: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fold channelwise (x - mu)/sd into 1x1 Conv1d (Cout, Cin, 1)."""
    mu_1d = mu.reshape(-1).astype(np.float32)
    sd_1d = sd.reshape(-1).astype(np.float32)
    w2d = w[:, :, 0]
    w_new = w2d / sd_1d[None, :]
    b_new = b - (w_new @ mu_1d)
    return w_new[:, :, None].astype(np.float32), b_new.astype(np.float32)


def export_neural_to_c99(name: str, art: dict[str, Any], out_h: Path) -> dict[str, Any]:
    """Export PicoLinear, PicoMLP, NanoDSTCN, or NanoHybrid to standalone zero-dep C99 INT8 header."""
    arch = art["arch"]
    sd_dict = art["qat8_state_dict"] if art.get("qat8_state_dict") is not None else art["folded_state_dict"]
    cid = _c_ident(name)
    in_ch = int(art["in_ch"])
    stat_dim = int(art["stat_dim"])
    seq_len = int(art["seq_len"])
    s_mu, s_sd = art["s_mu"].reshape(-1), art["s_sd"].reshape(-1)
    st_mu, st_sd = art["st_mu"].reshape(-1), art["st_sd"].reshape(-1)

    lines = [
        f"/* Auto-generated standalone C99 INT8 edge student: {name} ({arch}) */",
        "#pragma once",
        "#include <stdint.h>",
        "#include <math.h>",
        "",
        f"#define {cid}_IN_CH {in_ch}",
        f"#define {cid}_SEQ_LEN {seq_len}",
        f"#define {cid}_STAT_DIM {stat_dim}",
        f"#define {cid}_NUM_CLASSES 9",
        "",
    ]

    # Helper softmax -> P(cheat) = sum_{c=4..7} softmax(logits)[c]
    helper_fn = f"""static inline float {cid}_cheat_prob_from_logits(const float logits[9]) {{
    float mx = logits[0];
    for (int i = 1; i < 9; ++i) if (logits[i] > mx) mx = logits[i];
    float ex[9], s = 0.0f;
    for (int i = 0; i < 9; ++i) {{ ex[i] = expf(logits[i] - mx); s += ex[i]; }}
    return (ex[4] + ex[5] + ex[6] + ex[7]) / s;
}}
"""

    if arch == "PicoLinear":
        w, b = sd_dict["fc.weight"], sd_dict["fc.bias"]
        qw, sw = quantize_tensor_per_channel(w, bits=8)
        lines += [
            _fmt_c_array_f32(st_mu, f"{cid}_STMU"), _fmt_c_array_f32(1.0 / st_sd, f"{cid}_STINV"),
            _fmt_c_array_i8(qw, f"{cid}_FC_W"), _fmt_c_array_f32(sw, f"{cid}_FC_S"), _fmt_c_array_f32(b, f"{cid}_FC_B"),
            helper_fn,
        ]
        lines.append(f"""static inline float {cid}_predict(const float *seq_unused, const float *stats) {{
    (void)seq_unused;
    float st_n[{stat_dim}];
    for (int i = 0; i < {stat_dim}; ++i) {{
        float v = (stats[i] - {cid}_STMU[i]) * {cid}_STINV[i];
        st_n[i] = v < -6.0f ? -6.0f : (v > 6.0f ? 6.0f : v);
    }}
    float logits[9];
    for (int o = 0; o < 9; ++o) {{
        float acc = 0.0f;
        const int8_t *row = &{cid}_FC_W[o * {stat_dim}];
        for (int i = 0; i < {stat_dim}; ++i) acc += (float)row[i] * st_n[i];
        logits[o] = acc * {cid}_FC_S[o] + {cid}_FC_B[o];
    }}
    return {cid}_cheat_prob_from_logits(logits);
}}
""")
        raw_bytes = qw.nbytes + sw.nbytes + b.nbytes

    elif arch.startswith("PicoMLP"):
        parts = arch.split("-")
        H = int(parts[1][1:])
        L = int(parts[2][1:]) if len(parts) > 2 else 1
        w1, b1 = sd_dict["fc1.weight"], sd_dict["fc1.bias"]
        qw1, sw1 = quantize_tensor_per_channel(w1, bits=8)
        wh, bh = sd_dict["head.weight"], sd_dict["head.bias"]
        qwh, swh = quantize_tensor_per_channel(wh, bits=8)
        lines += [
            _fmt_c_array_f32(st_mu, f"{cid}_STMU"), _fmt_c_array_f32(1.0 / st_sd, f"{cid}_STINV"),
            _fmt_c_array_i8(qw1, f"{cid}_W1"), _fmt_c_array_f32(sw1, f"{cid}_S1"), _fmt_c_array_f32(b1, f"{cid}_B1"),
        ]
        raw_bytes = qw1.nbytes + sw1.nbytes + b1.nbytes + qwh.nbytes + swh.nbytes + bh.nbytes
        if L >= 2:
            w2, b2 = sd_dict["fc2.weight"], sd_dict["fc2.bias"]
            qw2, sw2 = quantize_tensor_per_channel(w2, bits=8)
            lines += [_fmt_c_array_i8(qw2, f"{cid}_W2"), _fmt_c_array_f32(sw2, f"{cid}_S2"), _fmt_c_array_f32(b2, f"{cid}_B2")]
            raw_bytes += qw2.nbytes + sw2.nbytes + b2.nbytes
        lines += [_fmt_c_array_i8(qwh, f"{cid}_WH"), _fmt_c_array_f32(swh, f"{cid}_SH"), _fmt_c_array_f32(bh, f"{cid}_BH"), helper_fn]
        layer2_code = ""
        if L >= 2:
            layer2_code = f"""    float h2[{H}];
    for (int o = 0; o < {H}; ++o) {{
        float acc = 0.0f;
        const int8_t *row = &{cid}_W2[o * {H}];
        for (int i = 0; i < {H}; ++i) acc += (float)row[i] * h1[i];
        float v = h1[o] + acc * {cid}_S2[o] + {cid}_B2[o];
        h2[o] = v > 0.0f ? v : 0.0f;
    }}
    const float *hf = h2;
"""
        else:
            layer2_code = "    const float *hf = h1;\n"
        lines.append(f"""static inline float {cid}_predict(const float *seq_unused, const float *stats) {{
    (void)seq_unused;
    float st_n[{stat_dim}];
    for (int i = 0; i < {stat_dim}; ++i) {{
        float v = (stats[i] - {cid}_STMU[i]) * {cid}_STINV[i];
        st_n[i] = v < -6.0f ? -6.0f : (v > 6.0f ? 6.0f : v);
    }}
    float h1[{H}];
    for (int o = 0; o < {H}; ++o) {{
        float acc = 0.0f;
        const int8_t *row = &{cid}_W1[o * {stat_dim}];
        for (int i = 0; i < {stat_dim}; ++i) acc += (float)row[i] * st_n[i];
        float v = acc * {cid}_S1[o] + {cid}_B1[o];
        h1[o] = v > 0.0f ? v : 0.0f;
    }}
{layer2_code}    float logits[9];
    for (int o = 0; o < 9; ++o) {{
        float acc = 0.0f;
        const int8_t *row = &{cid}_WH[o * {H}];
        for (int i = 0; i < {H}; ++i) acc += (float)row[i] * hf[i];
        logits[o] = acc * {cid}_SH[o] + {cid}_BH[o];
    }}
    return {cid}_cheat_prob_from_logits(logits);
}}
""")

    elif arch.startswith("NanoDSTCN") or arch.startswith("NanoHybrid"):
        is_hybrid = arch.startswith("NanoHybrid")
        parts = arch.split("-")
        C = int(parts[1][1:])
        D = int(parts[2][1:])
        H_st = int(parts[3][1:]) if is_hybrid else 0
        dilations = [1, 2, 4][:D]

        # Note: fold input standardization into stem (and stat_fc for hybrid), clamping done in C99 for exact parity
        lines += [_fmt_c_array_f32(s_mu, f"{cid}_SMU"), _fmt_c_array_f32(1.0 / s_sd, f"{cid}_SINV")]
        raw_bytes = 0
        if is_hybrid:
            lines += [_fmt_c_array_f32(st_mu, f"{cid}_STMU"), _fmt_c_array_f32(1.0 / st_sd, f"{cid}_STINV")]

        sw_t, sb_t = sd_dict["stem.weight"][:, :, 0], sd_dict["stem.bias"]
        qst, sst = quantize_tensor_per_channel(sw_t, bits=8)
        lines += [_fmt_c_array_i8(qst, f"{cid}_STEM_W"), _fmt_c_array_f32(sst, f"{cid}_STEM_S"), _fmt_c_array_f32(sb_t, f"{cid}_STEM_B")]
        raw_bytes += qst.nbytes + sst.nbytes + sb_t.nbytes

        for bi in range(D):
            dw = sd_dict[f"blocks.{bi}.dw.weight"][:, 0, :]  # (C, 3)
            db = sd_dict[f"blocks.{bi}.dw.bias"]
            qdw, sdw = quantize_tensor_per_channel(dw, bits=8)
            pw = sd_dict[f"blocks.{bi}.pw.weight"][:, :, 0]  # (C, C)
            pb = sd_dict[f"blocks.{bi}.pw.bias"]
            qpw, spw = quantize_tensor_per_channel(pw, bits=8)
            lines += [
                _fmt_c_array_i8(qdw, f"{cid}_B{bi}_DW_W"), _fmt_c_array_f32(sdw, f"{cid}_B{bi}_DW_S"), _fmt_c_array_f32(db, f"{cid}_B{bi}_DW_B"),
                _fmt_c_array_i8(qpw, f"{cid}_B{bi}_PW_W"), _fmt_c_array_f32(spw, f"{cid}_B{bi}_PW_S"), _fmt_c_array_f32(pb, f"{cid}_B{bi}_PW_B"),
            ]
            raw_bytes += qdw.nbytes + sdw.nbytes + db.nbytes + qpw.nbytes + spw.nbytes + pb.nbytes

        if is_hybrid:
            sfw, sfb = sd_dict["stat_fc.weight"], sd_dict["stat_fc.bias"]
            qsf, ssf = quantize_tensor_per_channel(sfw, bits=8)
            lines += [_fmt_c_array_i8(qsf, f"{cid}_SF_W"), _fmt_c_array_f32(ssf, f"{cid}_SF_S"), _fmt_c_array_f32(sfb, f"{cid}_SF_B")]
            raw_bytes += qsf.nbytes + ssf.nbytes + sfb.nbytes

        hw, hb = sd_dict["head.weight"], sd_dict["head.bias"]
        qhw, shw = quantize_tensor_per_channel(hw, bits=8)
        lines += [_fmt_c_array_i8(qhw, f"{cid}_HEAD_W"), _fmt_c_array_f32(shw, f"{cid}_HEAD_S"), _fmt_c_array_f32(hb, f"{cid}_HEAD_B"), helper_fn]
        raw_bytes += qhw.nbytes + shw.nbytes + hb.nbytes

        blk_code = []
        for bi, dil in enumerate(dilations):
            blk_code.append(f"""    /* Block {bi} (dilation={dil}) */
    for (int c = 0; c < {C}; ++c) {{
        const int8_t *dw = &{cid}_B{bi}_DW_W[c * 3];
        float sc = {cid}_B{bi}_DW_S[c], bi_v = {cid}_B{bi}_DW_B[c];
        for (int t = 0; t < {seq_len}; ++t) {{
            float acc = 0.0f;
            int tm = t - {dil}, tp = t + {dil};
            if (tm >= 0) acc += (float)dw[0] * bufA[c * {seq_len} + tm];
            acc += (float)dw[1] * bufA[c * {seq_len} + t];
            if (tp < {seq_len}) acc += (float)dw[2] * bufA[c * {seq_len} + tp];
            float v = acc * sc + bi_v;
            bufB[c * {seq_len} + t] = v > 0.0f ? v : 0.0f;
        }}
    }}
    for (int o = 0; o < {C}; ++o) {{
        const int8_t *pw = &{cid}_B{bi}_PW_W[o * {C}];
        float sc = {cid}_B{bi}_PW_S[o], bi_v = {cid}_B{bi}_PW_B[o];
        for (int t = 0; t < {seq_len}; ++t) {{
            float acc = 0.0f;
            for (int c = 0; c < {C}; ++c) acc += (float)pw[c] * bufB[c * {seq_len} + t];
            float v = bufA[o * {seq_len} + t] + acc * sc + bi_v;
            bufC[o * {seq_len} + t] = v > 0.0f ? v : 0.0f;
        }}
    }}
    for (int i = 0; i < {C * seq_len}; ++i) bufA[i] = bufC[i];
""")

        head_in = 2 * C + H_st
        stat_branch = ""
        if is_hybrid:
            stat_branch = f"""    float st_n[{stat_dim}];
    for (int i = 0; i < {stat_dim}; ++i) {{
        float v = (stats[i] - {cid}_STMU[i]) * {cid}_STINV[i];
        st_n[i] = v < -6.0f ? -6.0f : (v > 6.0f ? 6.0f : v);
    }}
    for (int o = 0; o < {H_st}; ++o) {{
        const int8_t *row = &{cid}_SF_W[o * {stat_dim}];
        float acc = 0.0f;
        for (int i = 0; i < {stat_dim}; ++i) acc += (float)row[i] * st_n[i];
        float v = acc * {cid}_SF_S[o] + {cid}_SF_B[o];
        feat[{2 * C} + o] = v > 0.0f ? v : 0.0f;
    }}
"""
        lines.append(f"""static inline float {cid}_predict(const float *seq_tc, const float *stats) {{
    {"(void)stats;" if not is_hybrid else ""}
    float seq_n[{seq_len * in_ch}];
    for (int t = 0; t < {seq_len}; ++t) {{
        for (int c = 0; c < {in_ch}; ++c) {{
            float v = (seq_tc[t * {in_ch} + c] - {cid}_SMU[c]) * {cid}_SINV[c];
            seq_n[t * {in_ch} + c] = v < -6.0f ? -6.0f : (v > 6.0f ? 6.0f : v);
        }}
    }}
    float bufA[{C * seq_len}], bufB[{C * seq_len}], bufC[{C * seq_len}];
    /* Stem 1x1 conv */
    for (int o = 0; o < {C}; ++o) {{
        const int8_t *row = &{cid}_STEM_W[o * {in_ch}];
        float sc = {cid}_STEM_S[o], bi_v = {cid}_STEM_B[o];
        for (int t = 0; t < {seq_len}; ++t) {{
            const float *xt = &seq_n[t * {in_ch}];
            float acc = 0.0f;
            for (int c = 0; c < {in_ch}; ++c) acc += (float)row[c] * xt[c];
            float v = acc * sc + bi_v;
            bufA[o * {seq_len} + t] = v > 0.0f ? v : 0.0f;
        }}
    }}
{"".join(blk_code)}    float feat[{head_in}];
    for (int c = 0; c < {C}; ++c) {{
        float sm = 0.0f, mx = bufA[c * {seq_len}];
        for (int t = 0; t < {seq_len}; ++t) {{
            float v = bufA[c * {seq_len} + t];
            sm += v;
            if (v > mx) mx = v;
        }}
        feat[c] = sm * {1.0 / seq_len:.7g}f;
        feat[{C} + c] = mx;
    }}
{stat_branch}    float logits[9];
    for (int o = 0; o < 9; ++o) {{
        const int8_t *row = &{cid}_HEAD_W[o * {head_in}];
        float acc = 0.0f;
        for (int i = 0; i < {head_in}; ++i) acc += (float)row[i] * feat[i];
        logits[o] = acc * {cid}_HEAD_S[o] + {cid}_HEAD_B[o];
    }}
    return {cid}_cheat_prob_from_logits(logits);
}}
""")
    else:
        raise ValueError(f"C99 export not implemented for {arch}")

    out_h.write_text("\n".join(lines))
    return {"header": str(out_h), "c_ident": cid, "quant_weight_bytes": int(raw_bytes)}


def export_gbdt_to_c99(name: str, art: dict[str, Any], out_h: Path) -> dict[str, Any]:
    """Transpile LightGBM distilled model directly into pure branch-only zero-dependency C99."""
    cid = _c_ident(name)
    dump = art["dump_model"]
    trees = dump["tree_info"]
    stat_dim = int(art["stat_dim"])

    lines = [
        f"/* Auto-generated standalone C99 branch-only Distilled GBDT: {name} ({len(trees)} trees) */",
        "#pragma once",
        "#include <math.h>",
        f"#define {cid}_STAT_DIM {stat_dim}",
        "",
    ]

    def _emit_node(node: dict, indent: str) -> list[str]:
        if "split_index" not in node:
            return [f"{indent}return {float(node['leaf_value']):.7e}f;"]
        fidx = int(node["split_feature"])
        thr = float(node["threshold"])
        out = [f"{indent}if (x[{fidx}] <= {thr:.7e}f) {{"]
        out += _emit_node(node["left_child"], indent + "  ")
        out.append(f"{indent}}} else {{")
        out += _emit_node(node["right_child"], indent + "  ")
        out.append(f"{indent}}}")
        return out

    for ti, tinfo in enumerate(trees):
        lines.append(f"static inline float {cid}_t{ti}(const float *x) {{")
        lines += _emit_node(tinfo["tree_structure"], "  ")
        lines.append("}")

    lines.append(f"static inline float {cid}_predict(const float *seq_unused, const float *x) {{")
    lines.append("  (void)seq_unused;")
    lines.append("  float s = 0.0f;")
    for ti in range(len(trees)):
        lines.append(f"  s += {cid}_t{ti}(x);")
    lines.append("  if (s > 12.0f) s = 12.0f; if (s < -12.0f) s = -12.0f;")
    lines.append("  return 1.0f / (1.0f + expf(-s));")
    lines.append("}")

    out_h.write_text("\n".join(lines))
    return {"header": str(out_h), "c_ident": cid, "quant_weight_bytes": int(art.get("bytes_int8", 0))}


def read_rapl_uj(sudo_pass: str | None) -> tuple[int, int] | None:
    """Read Intel RAPL package-0 and core energy counters in microjoules."""
    p_pkg = "/sys/class/powercap/intel-rapl:0/energy_uj"
    p_core = "/sys/class/powercap/intel-rapl:0:0/energy_uj"
    try:
        return int(Path(p_pkg).read_text().strip()), int(Path(p_core).read_text().strip())
    except PermissionError:
        if not sudo_pass:
            return None
        res = subprocess.run(
            ["sudo", "-S", "cat", p_pkg, p_core],
            input=sudo_pass + "\n",
            capture_output=True,
            text=True,
            timeout=10,
        )
        if res.returncode != 0:
            return None
        nums = [int(x) for x in res.stdout.strip().splitlines() if x.strip().isdigit()]
        return (nums[0], nums[1]) if len(nums) >= 2 else None


def get_binary_code_rodata_bytes(bin_path: Path) -> int:
    """Return exact .text + .rodata size (bytes) of compiled inference object using `size`."""
    res = subprocess.run(["size", str(bin_path)], capture_output=True, text=True, check=True)
    # Berkeley format: text data bss dec hex filename
    vals = res.stdout.strip().splitlines()[1].split()
    return int(vals[0]) + int(vals[1])


def main():
    t0 = time.time()
    champs = pickle.load(open(WORK_DIR / "champion_models.pkl", "rb"))
    zf = np.load(WORK_DIR / "edge_features_30f.npz", allow_pickle=True)

    # Select representative Pareto champions spanning 1 KB -> 100 KB across all families!
    selected_names = [
        "D_PicoLinear_p26_6fps_KD",
        "E_PicoMLP16_top10_6fps",
        "D_PicoMLP_h12_p26_6fps_KD",
        "D_PicoMLP_h32_p26_6fps_KD",
        "D_PicoMLP_h48_L2_p48_6fps_KD",
        "D_NanoDSTCN_c8_d1_p26_6fps_KD",
        "E_DSTCN16_top10_6fps",
        "D_NanoDSTCN_c16_d2_p26_6fps_KD",
        "D_NanoDSTCN_c24_d2_p48_6fps_KD",
        "D_NanoDSTCN_c32_d3_p48_10fps_KD",
        "D_NanoHybrid_c12_h16_p26_6fps_KD",
        "D_NanoHybrid_c16_h24_p48_6fps_KD",
        "D_NanoHybrid_c24_h32_p48_10fps_KD",
        "D_NanoHybrid_c32_h48_ph56_10fps_KD",
        "D_GBDT_10t_d3_p26_6fps_KD",
        "D_GBDT_25t_d3_p26_6fps_KD",
        "D_GBDT_50t_d4_p48_6fps_KD",
        "D_GBDT_100t_d4_p48_10fps_KD",
        "D_GBDT_150t_d4_ph56_10fps_KD",
        "D_NanoBiGRU_h16_p26_6fps_KD",
        "D_NanoBiGRU_h32_p48_10fps_KD",
    ]
    selected_names = [n for n in selected_names if n in champs]
    print(f"[INFO] Exporting & benchmarking {len(selected_names)} Pareto champions...", flush=True)

    # Prepare C99 headers + standalone test/bench binaries + verify numerical parity on 64 real test clips
    c99_specs = {}
    bench_rows = []

    for nm in selected_names:
        entry = champs[nm]
        meta = entry["meta"]
        art = entry["artifact"]
        arch = art["arch"]
        mod = art["modality"]
        fps = int(art["fps"])
        seq_te = subsample_fps(zf[f"te_{mod}"].astype(np.float32), fps)
        if art.get("chan_idx") is not None:
            seq_te = seq_te[:, :, art["chan_idx"]]
        stat_te = build_clip_stats(seq_te)
        seq64 = np.ascontiguousarray(seq_te[:64], dtype=np.float32)
        stat64 = np.ascontiguousarray(stat_te[:64], dtype=np.float32)

        # 1) Benchmark PyTorch FP32 single-thread latency (batch_size=1) for neural models
        torch.set_num_threads(1)
        pt_med_us = np.nan
        pt_p95_us = np.nan
        py_ref_probs = None

        if not arch.startswith("GBDT"):
            # Reconstruct folded model in PyTorch
            in_ch, stat_dim = int(art["in_ch"]), int(art["stat_dim"])
            if arch == "PicoLinear":
                m_pt = PicoLinear(stat_dim)
            elif arch.startswith("PicoMLP"):
                ps = arch.split("-")
                m_pt = PicoMLP(stat_dim, hidden=int(ps[1][1:]), n_layers=int(ps[2][1:]) if len(ps) > 2 else 1)
            elif arch.startswith("NanoDSTCN"):
                ps = arch.split("-")
                m_pt = NanoDSTCN(in_ch, ch=int(ps[1][1:]), depth=int(ps[2][1:]))
            elif arch.startswith("NanoHybrid"):
                ps = arch.split("-")
                m_pt = NanoHybrid(in_ch, stat_dim, ch=int(ps[1][1:]), depth=int(ps[2][1:]), stat_hidden=int(ps[3][1:]))
            elif arch.startswith("NanoBiGRU"):
                m_pt = NanoBiGRU(in_ch, hidden=int(arch.split("-")[1][1:]))
            m_pt = m_pt.fold_bn()
            sd_use = art["qat8_state_dict"] if art.get("qat8_state_dict") is not None else art["folded_state_dict"]
            m_pt.load_state_dict({k: torch.from_numpy(v) for k, v in sd_use.items()}, strict=True)
            m_pt.eval()

            # Compute exact Python reference probs on 64 test clips
            s_mu, s_sd = art["s_mu"], art["s_sd"]
            st_mu, st_sd = art["st_mu"], art["st_sd"]
            xs = torch.from_numpy(np.clip((seq64 - s_mu) / s_sd, -6.0, 6.0))
            xt = torch.from_numpy(np.clip((stat64 - st_mu) / st_sd, -6.0, 6.0))
            with torch.no_grad():
                py_ref_probs = F.softmax(m_pt(xs, xt), dim=-1)[:, 4:8].sum(1).numpy()

            # Latency benchmark (PyTorch single-thread, batch=1, 400 iters)
            xs1, xt1 = xs[:1], xt[:1]
            with torch.no_grad():
                for _ in range(30):
                    m_pt(xs1, xt1)
                times_pt = []
                for i in range(400):
                    t_a = time.perf_counter_ns()
                    m_pt(xs[i % 64 : i % 64 + 1], xt[i % 64 : i % 64 + 1])
                    times_pt.append((time.perf_counter_ns() - t_a) / 1000.0)
            pt_med_us = float(np.median(times_pt))
            pt_p95_us = float(np.percentile(times_pt, 95))
        else:
            raw_ref = art["sample_raw_pred"]
            py_ref_probs = 1.0 / (1.0 + np.exp(-np.clip(raw_ref, -12.0, 12.0)))

        # 2) Export to C99 (all architectures except NanoBiGRU)
        c99_portable_us = np.nan
        c99_native_us = np.nan
        c99_code_kb = np.nan
        c99_max_diff = np.nan
        c99_bin_native = None
        c99_iters_2s = 0

        if not arch.startswith("NanoBiGRU"):
            cid = _c_ident(nm)
            hdr_path = C99_DIR / f"{cid}.h"
            if arch.startswith("GBDT"):
                info_c = export_gbdt_to_c99(nm, art, hdr_path)
            else:
                info_c = export_neural_to_c99(nm, art, hdr_path)

            # Write compact C99 driver for (1) parity check, (2) .o code+rodata size, (3) latency & RAPL loop
            c_obj_src = WORK_DIR / f"obj_{cid}.c"
            c_obj_src.write_text(f'#include "{hdr_path}"\nfloat entry_predict(const float *s, const float *t) {{ return {cid}_predict(s, t); }}\n')
            obj_o = WORK_DIR / f"obj_{cid}.o"
            subprocess.run(["gcc", "-O3", "-c", str(c_obj_src), "-o", str(obj_o)], check=True)
            c99_code_kb = round(get_binary_code_rodata_bytes(obj_o) / 1024.0, 3)

            # Save 64 real test clips into binary file for C99 driver
            seq_bin = WORK_DIR / f"seq64_{cid}.bin"
            stat_bin = WORK_DIR / f"stat64_{cid}.bin"
            seq64.tofile(seq_bin)
            stat64.tofile(stat_bin)

            c_drv = WORK_DIR / f"drv_{cid}.c"
            c_drv.write_text(f"""#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include "{hdr_path}"

static inline double now_sec(void) {{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}}

int main(int argc, char **argv) {{
    int n_iters = argc > 1 ? atoi(argv[1]) : 10000;
    int dump_64 = argc > 2 ? atoi(argv[2]) : 0;
    const int n_seq = 64 * {int(seq64.shape[1]) * int(seq64.shape[2])};
    const int n_st  = 64 * {int(stat64.shape[1])};
    float *seqs = (float*)malloc((size_t)n_seq * sizeof(float));
    float *stats = (float*)malloc((size_t)n_st * sizeof(float));
    FILE *f1 = fopen("{seq_bin}", "rb");
    FILE *f2 = fopen("{stat_bin}", "rb");
    if (!f1 || !f2) return 2;
    if (fread(seqs, sizeof(float), (size_t)n_seq, f1) != (size_t)n_seq) return 3;
    if (fread(stats, sizeof(float), (size_t)n_st, f2) != (size_t)n_st) return 4;
    fclose(f1); fclose(f2);

    if (dump_64) {{
        for (int i = 0; i < 64; ++i) {{
            float p = {cid}_predict(&seqs[i * {int(seq64.shape[1]) * int(seq64.shape[2])}], &stats[i * {int(stat64.shape[1])}]);
            printf("%.7f\\n", p);
        }}
        free(seqs); free(stats);
        return 0;
    }}

    /* Warmup */
    volatile float sink = 0.0f;
    for (int i = 0; i < 2000; ++i) {{
        int k = i & 63;
        sink += {cid}_predict(&seqs[k * {int(seq64.shape[1]) * int(seq64.shape[2])}], &stats[k * {int(stat64.shape[1])}]);
    }}

    double t0 = now_sec();
    for (int i = 0; i < n_iters; ++i) {{
        int k = i & 63;
        sink += {cid}_predict(&seqs[k * {int(seq64.shape[1]) * int(seq64.shape[2])}], &stats[k * {int(stat64.shape[1])}]);
    }}
    double dt = now_sec() - t0;
    printf("%.9f %.6f\\n", dt, (double)sink);
    free(seqs); free(stats);
    return 0;
}}
""")
            bin_port = WORK_DIR / f"bin_port_{cid}"
            bin_nat = WORK_DIR / f"bin_nat_{cid}"
            subprocess.run(["gcc", "-O3", str(c_drv), "-lm", "-o", str(bin_port)], check=True)
            subprocess.run(["gcc", "-O3", "-march=native", str(c_drv), "-lm", "-o", str(bin_nat)], check=True)

            # Exact parity check on 64 real test clips!
            p_chk = subprocess.run([str(bin_nat), "1", "1"], capture_output=True, text=True, check=True)
            c_probs = np.array([float(x) for x in p_chk.stdout.strip().splitlines()], dtype=np.float32)
            c99_max_diff = float(np.max(np.abs(c_probs - py_ref_probs)))

            # Calibrate quick timing (portable & native)
            def _time_bin(bp: Path) -> tuple[float, int]:
                # Probe 2000 iters first
                r0 = subprocess.run(["taskset", "-c", "0", str(bp), "2000", "0"], capture_output=True, text=True, check=True)
                dt0 = max(float(r0.stdout.strip().split()[0]), 1e-6)
                # Run ~0.35s for stable latency
                n_rep = max(5000, min(5_000_000, int(0.35 / (dt0 / 2000.0))))
                r1 = subprocess.run(["taskset", "-c", "0", str(bp), str(n_rep), "0"], capture_output=True, text=True, check=True)
                dt1 = float(r1.stdout.strip().split()[0])
                us = (dt1 / n_rep) * 1e6
                n_2s = max(10000, min(50_000_000, int(2.2 / (dt1 / n_rep))))
                return us, n_2s

            c99_portable_us, _ = _time_bin(bin_port)
            c99_native_us, c99_iters_2s = _time_bin(bin_nat)
            c99_bin_native = str(bin_nat)

        row = {
            "name": nm,
            "arch": arch,
            "modality": mod,
            "fps": fps,
            "in_ch": int(art["in_ch"]),
            "rule_F1": meta["rule_F1"],
            "vis_F1": meta["vis_F1"],
            "vis_AUC": meta["vis_AUC"],
            "test_agree_teacher": meta["test_agree_teacher"],
            "params": meta["params"],
            "macs": meta["macs"],
            "kb_fp32": meta["kb_fp32"],
            "kb_int8": meta["kb_int8"],
            "kb_int4": meta["kb_int4"],
            "c99_obj_kb": c99_code_kb,
            "c99_max_diff": round(c99_max_diff, 6) if np.isfinite(c99_max_diff) else np.nan,
            "pt_fp32_us": round(pt_med_us, 2) if np.isfinite(pt_med_us) else np.nan,
            "c99_port_us": round(c99_portable_us, 3) if np.isfinite(c99_portable_us) else np.nan,
            "c99_native_us": round(c99_native_us, 3) if np.isfinite(c99_native_us) else np.nan,
            "c99_bin_native": c99_bin_native,
            "c99_iters_2s": int(c99_iters_2s),
        }
        # Add INT8 QAT accuracy if available
        qm = entry.get("quant_metrics", {})
        row["int8_qat_visF1"] = qm["int8_qat"]["vis_F1"] if "int8_qat" in qm else meta["vis_F1"]
        row["int8_qat_ruleF1"] = qm["int8_qat"]["rule_F1"] if "int8_qat" in qm else meta["rule_F1"]
        row["int4_qat_visF1"] = qm["int4_qat"]["vis_F1"] if "int4_qat" in qm else np.nan
        bench_rows.append(row)
        print(
            f"  [EXPORT+TIME] {nm:34s} | VisF1={row['int8_qat_visF1']:.4f} | INT8={row['kb_int8']:5.2f} KB (obj={row['c99_obj_kb']} KB) "
            f"| PyTorch={row['pt_fp32_us']} us | C99-nat={row['c99_native_us']} us | diff={row['c99_max_diff']}",
            flush=True,
        )

    # 3) Write standalone RAPL runner manifest so hardware energy can be measured in ONE clean root invocation!
    rapl_manifest = [
        {"name": r["name"], "bin": r["c99_bin_native"], "iters": r["c99_iters_2s"]}
        for r in bench_rows
        if r["c99_bin_native"] is not None
    ]
    with open(WORK_DIR / "rapl_manifest.json", "w") as f:
        json.dump(rapl_manifest, f, indent=2)

    df_b = pd.DataFrame([{k: v for k, v in r.items() if k not in ("c99_bin_native", "c99_iters_2s")} for r in bench_rows])
    df_b.to_csv(RES_DIR / "hardware_benchmark_pre_rapl.csv", index=False)
    print(f"[DONE] Exported {len(rapl_manifest)} standalone C99 INT8/GBDT headers to {C99_DIR} in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
