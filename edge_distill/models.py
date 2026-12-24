"""Ultra-compact, edge-exportable student architectures, QAT/PTQ quantization, and MAC/size accounting.

All models are designed for:
  - Strict single-clip (batch_size = 1) inference
  - Folded BatchNorm -> zero runtime BN overhead
  - Clean symmetric per-channel INT8 and INT4 weight quantization
  - Direct zero-dependency C99 bare-metal export
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Temporal Subsampling & Per-Clip Summary Statistics (Strictly Isolated)
# =============================================================================
def subsample_fps(seq: np.ndarray, fps: int) -> np.ndarray:
    """Uniformly subsample a 30 FPS clip (N, 30, C) to `fps` frames strictly within each clip."""
    t_in = seq.shape[1]
    if fps >= t_in:
        return seq.astype(np.float32, copy=False)
    idx = np.linspace(0, t_in - 1, num=fps, dtype=np.int64)
    return seq[:, idx, :].astype(np.float32, copy=False)


def build_clip_stats(seq: np.ndarray) -> np.ndarray:
    """Strictly per-clip 8-statistic temporal summary: (N, T, C) -> (N, 8*C).

    Stats per channel:
      0: mean
      1: std
      2: min
      3: max
      4: range (max - min)
      5: half_diff (mean(2nd half) - mean(1st half))  <- onset/direction cue
      6: mean(|dx|) (average frame-to-frame speed)
      7: max(|dx|)  (peak motion spike)
    """
    x = np.asarray(seq, dtype=np.float32)
    n, t, c = x.shape
    half = max(1, t // 2)
    mean_v = x.mean(axis=1)
    std_v = x.std(axis=1)
    min_v = x.min(axis=1)
    max_v = x.max(axis=1)
    rng_v = max_v - min_v
    half_diff = x[:, half:, :].mean(axis=1) - x[:, :half, :].mean(axis=1)
    if t >= 2:
        adx = np.abs(np.diff(x, axis=1))
        vel_mean = adx.mean(axis=1)
        vel_max = adx.max(axis=1)
    else:
        vel_mean = np.zeros((n, c), dtype=np.float32)
        vel_max = np.zeros((n, c), dtype=np.float32)
    out = np.concatenate([mean_v, std_v, min_v, max_v, rng_v, half_diff, vel_mean, vel_max], axis=1)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


# =============================================================================
# 2. Symmetric Per-Channel Fake Quantization (QAT STE) & Exact PTQ Helpers
# =============================================================================
def fake_quant_per_channel(w: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """Straight-through symmetric per-output-channel weight quantization (INT8 or INT4)."""
    qmax = (1 << (bits - 1)) - 1  # 127 for INT8, 7 for INT4
    reduce_dims = tuple(range(1, w.ndim))
    max_val = w.detach().abs().amax(dim=reduce_dims, keepdim=True).clamp(min=1e-8)
    scale = max_val / float(qmax)
    q = torch.clamp(torch.round(w / scale), -qmax, qmax)
    w_q = q * scale
    return w + (w_q - w).detach()


def quantize_tensor_per_channel(w_np: np.ndarray, bits: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Quantize weight array along dim 0 -> (int8_array, fp32_scales_per_out_channel)."""
    qmax = (1 << (bits - 1)) - 1
    w = np.asarray(w_np, dtype=np.float32)
    axes = tuple(range(1, w.ndim))
    max_val = np.maximum(np.abs(w).max(axis=axes), 1e-8)
    scales = (max_val / float(qmax)).astype(np.float32)
    reshape_s = (-1,) + (1,) * (w.ndim - 1)
    q = np.clip(np.round(w / scales.reshape(reshape_s)), -qmax, qmax).astype(np.int8)
    return q, scales


def dequantize_tensor_per_channel(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    reshape_s = (-1,) + (1,) * (q.ndim - 1)
    return (q.astype(np.float32) * scales.reshape(reshape_s)).astype(np.float32)


class QLinear(nn.Linear):
    """Linear layer with optional QAT weight fake-quantization (bits=None|8|4)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__(in_features, out_features, bias=bias)
        self.qat_bits: int | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = fake_quant_per_channel(self.weight, self.qat_bits) if self.qat_bits else self.weight
        return F.linear(x, w, self.bias)


class QConv1d(nn.Conv1d):
    """Conv1d layer with optional QAT weight fake-quantization (bits=None|8|4)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.qat_bits: int | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = fake_quant_per_channel(self.weight, self.qat_bits) if self.qat_bits else self.weight
        return F.conv1d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)


def set_qat_bits(model: nn.Module, bits: int | None) -> None:
    for m in model.modules():
        if isinstance(m, (QLinear, QConv1d)):
            m.qat_bits = bits


def fold_bn1d_into_layer(layer: nn.Module, bn: nn.BatchNorm1d) -> None:
    """In-place exact algebraic folding of BatchNorm1d into preceding Conv1d or Linear."""
    with torch.no_grad():
        gamma = bn.weight.detach() if bn.affine else torch.ones_like(bn.running_mean)
        beta = bn.bias.detach() if bn.affine else torch.zeros_like(bn.running_mean)
        mean = bn.running_mean.detach()
        inv_std = torch.rsqrt(bn.running_var.detach() + bn.eps)
        scale = gamma * inv_std
        if layer.bias is None:
            layer.bias = nn.Parameter(torch.zeros_like(mean))
        if isinstance(layer, nn.Conv1d):
            layer.weight.mul_(scale.view(-1, 1, 1))
        else:
            layer.weight.mul_(scale.view(-1, 1))
        layer.bias.copy_((layer.bias.detach() - mean) * scale + beta)


# =============================================================================
# 3. Ultra-Compact Edge Student Architectures
# =============================================================================
class PicoLinear(nn.Module):
    """Absolute minimum-size linear 9-class classifier over clip statistics (~0.5–2 KB INT8)."""

    def __init__(self, stat_dim: int, num_classes: int = 9):
        super().__init__()
        self.arch_name = "PicoLinear"
        self.input_mode = "stats"
        self.stat_dim = stat_dim
        self.num_classes = num_classes
        self.fc = QLinear(stat_dim, num_classes)

    def forward(self, seq: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
        return self.fc(stats)

    def fold_bn(self) -> "PicoLinear":
        return copy.deepcopy(self).eval()


class PicoMLP(nn.Module):
    """1- or 2-hidden-layer MLP over clip statistics (~2–35 KB INT8, < 10 us in C99)."""

    def __init__(self, stat_dim: int, hidden: int = 32, n_layers: int = 1, dropout: float = 0.25, num_classes: int = 9):
        super().__init__()
        self.arch_name = f"PicoMLP-h{hidden}-L{n_layers}"
        self.input_mode = "stats"
        self.stat_dim = stat_dim
        self.hidden = hidden
        self.n_layers = n_layers
        self.num_classes = num_classes

        self.fc1 = QLinear(stat_dim, hidden)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.drop = nn.Dropout(dropout)
        if n_layers >= 2:
            self.fc2 = QLinear(hidden, hidden)
            self.bn2 = nn.BatchNorm1d(hidden)
        else:
            self.fc2 = None
            self.bn2 = None
        self.head = QLinear(hidden, num_classes)

    def forward(self, seq: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
        h = self.fc1(stats)
        if self.bn1 is not None:
            h = self.bn1(h)
        h = self.drop(F.relu(h))
        if self.fc2 is not None:
            h2 = self.fc2(h)
            if self.bn2 is not None:
                h2 = self.bn2(h2)
            h = self.drop(F.relu(h + h2))
        return self.head(h)

    def fold_bn(self) -> "PicoMLP":
        m = copy.deepcopy(self).eval()
        if m.bn1 is not None:
            fold_bn1d_into_layer(m.fc1, m.bn1)
            m.bn1 = None
        if m.fc2 is not None and m.bn2 is not None:
            fold_bn1d_into_layer(m.fc2, m.bn2)
            m.bn2 = None
        return m


class DSResBlock1D(nn.Module):
    """Depthwise-Separable Dilated 1D Conv Residual Block (zero attention, CMSIS-NN/NEON native)."""

    def __init__(self, ch: int, dilation: int = 1, dropout: float = 0.15):
        super().__init__()
        self.dilation = dilation
        self.dw = QConv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation, groups=ch, bias=True)
        self.bn1 = nn.BatchNorm1d(ch)
        self.pw = QConv1d(ch, ch, kernel_size=1, bias=True)
        self.bn2 = nn.BatchNorm1d(ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x)
        if self.bn1 is not None:
            h = self.bn1(h)
        h = F.relu(h)
        h = self.pw(h)
        if self.bn2 is not None:
            h = self.bn2(h)
        h = self.drop(h)
        return F.relu(x + h)

    def fold_bn_inplace(self) -> None:
        if self.bn1 is not None:
            fold_bn1d_into_layer(self.dw, self.bn1)
            self.bn1 = None
        if self.bn2 is not None:
            fold_bn1d_into_layer(self.pw, self.bn2)
            self.bn2 = None


class NanoDSTCN(nn.Module):
    """Ultra-compact Depthwise-Separable 1D-TCN (~1.5–40 KB INT8)."""

    def __init__(self, in_ch: int, ch: int = 24, depth: int = 2, dropout: float = 0.20, num_classes: int = 9):
        super().__init__()
        self.arch_name = f"NanoDSTCN-c{ch}-d{depth}"
        self.input_mode = "seq"
        self.in_ch = in_ch
        self.ch = ch
        self.depth = depth
        self.num_classes = num_classes

        self.stem = QConv1d(in_ch, ch, kernel_size=1, bias=True)
        self.stem_bn = nn.BatchNorm1d(ch)
        dilations = [1, 2, 4][:depth]
        self.blocks = nn.ModuleList([DSResBlock1D(ch, dilation=d, dropout=dropout) for d in dilations])
        self.drop = nn.Dropout(dropout)
        self.head = QLinear(ch * 2, num_classes)

    def forward(self, seq: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
        x = seq.transpose(1, 2)  # (B, C, T)
        h = self.stem(x)
        if self.stem_bn is not None:
            h = self.stem_bn(h)
        h = F.relu(h)
        for blk in self.blocks:
            h = blk(h)
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return self.head(self.drop(pooled))

    def fold_bn(self) -> "NanoDSTCN":
        m = copy.deepcopy(self).eval()
        if m.stem_bn is not None:
            fold_bn1d_into_layer(m.stem, m.stem_bn)
            m.stem_bn = None
        for blk in m.blocks:
            blk.fold_bn_inplace()
        return m


class NanoHybrid(nn.Module):
    """Fuses a micro DS-TCN temporal branch with a micro clip-stat MLP branch (~6–25 KB INT8)."""

    def __init__(
        self,
        in_ch: int,
        stat_dim: int,
        ch: int = 16,
        depth: int = 2,
        stat_hidden: int = 24,
        dropout: float = 0.25,
        num_classes: int = 9,
    ):
        super().__init__()
        self.arch_name = f"NanoHybrid-c{ch}-d{depth}-h{stat_hidden}"
        self.input_mode = "both"
        self.in_ch = in_ch
        self.stat_dim = stat_dim
        self.ch = ch
        self.depth = depth
        self.stat_hidden = stat_hidden
        self.num_classes = num_classes

        self.stem = QConv1d(in_ch, ch, kernel_size=1, bias=True)
        self.stem_bn = nn.BatchNorm1d(ch)
        dilations = [1, 2, 4][:depth]
        self.blocks = nn.ModuleList([DSResBlock1D(ch, dilation=d, dropout=dropout * 0.7) for d in dilations])

        self.stat_fc = QLinear(stat_dim, stat_hidden)
        self.stat_bn = nn.BatchNorm1d(stat_hidden)
        self.drop = nn.Dropout(dropout)
        self.head = QLinear(ch * 2 + stat_hidden, num_classes)

    def forward(self, seq: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
        x = seq.transpose(1, 2)
        h = self.stem(x)
        if self.stem_bn is not None:
            h = self.stem_bn(h)
        h = F.relu(h)
        for blk in self.blocks:
            h = blk(h)
        t_feat = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)

        s = self.stat_fc(stats)
        if self.stat_bn is not None:
            s = self.stat_bn(s)
        s = F.relu(s)
        return self.head(self.drop(torch.cat([t_feat, s], dim=-1)))

    def fold_bn(self) -> "NanoHybrid":
        m = copy.deepcopy(self).eval()
        if m.stem_bn is not None:
            fold_bn1d_into_layer(m.stem, m.stem_bn)
            m.stem_bn = None
        for blk in m.blocks:
            blk.fold_bn_inplace()
        if m.stat_bn is not None:
            fold_bn1d_into_layer(m.stat_fc, m.stat_bn)
            m.stat_bn = None
        return m


class NanoBiGRU(nn.Module):
    """Compact Bidirectional GRU baseline for latency/power comparison against DS-TCN & MLP."""

    def __init__(self, in_ch: int, hidden: int = 24, dropout: float = 0.25, num_classes: int = 9):
        super().__init__()
        self.arch_name = f"NanoBiGRU-h{hidden}"
        self.input_mode = "seq"
        self.in_ch = in_ch
        self.hidden = hidden
        self.num_classes = num_classes
        self.gru = nn.GRU(in_ch, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.head = QLinear(hidden * 4, num_classes)

    def forward(self, seq: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(seq)  # (B, T, 2*H)
        pooled = torch.cat([out.mean(dim=1), out.amax(dim=1)], dim=-1)
        return self.head(self.drop(pooled))

    def fold_bn(self) -> "NanoBiGRU":
        return copy.deepcopy(self).eval()


# =============================================================================
# 4. Exact Model Complexity (Params, MACs, Serialized Bytes for FP32/FP16/INT8/INT4)
# =============================================================================
def count_params_and_sizes(model: nn.Module, seq_len: int = 30) -> dict[str, Any]:
    """Compute exact folded parameter count, MACs/clip, and exact binary payload bytes."""
    m = model.fold_bn() if hasattr(model, "fold_bn") else copy.deepcopy(model).eval()
    total_params = sum(p.numel() for p in m.parameters())

    # Exact byte size accounting:
    # - Weights (2D/3D tensors): 4B (FP32), 2B (FP16), 1B + 4B/out_ch scale (INT8), 0.5B + 2B/out_ch scale (INT4)
    # - Biases (1D tensors): 4B (FP32), 2B (FP16/INT8/INT4)
    bytes_fp32 = 0
    bytes_fp16 = 0
    bytes_int8 = 0
    bytes_int4 = 0
    for name, p in m.named_parameters():
        n = p.numel()
        bytes_fp32 += n * 4
        bytes_fp16 += n * 2
        if p.ndim >= 2:
            out_ch = p.shape[0]
            bytes_int8 += n * 1 + out_ch * 4
            bytes_int4 += math.ceil(n / 2) + out_ch * 2
        else:
            bytes_int8 += n * 4  # keep fp32 bias for exact C99 accumulator
            bytes_int4 += n * 2

    # Exact MACs per single clip (batch_size=1)
    macs = 0
    for mod in m.modules():
        if isinstance(mod, nn.Linear):
            macs += mod.in_features * mod.out_features
        elif isinstance(mod, nn.Conv1d):
            # padding preserves seq_len
            macs += seq_len * mod.out_channels * (mod.in_channels // mod.groups) * mod.kernel_size[0]
        elif isinstance(mod, nn.GRU):
            dirs = 2 if mod.bidirectional else 1
            h = mod.hidden_size
            inp = mod.input_size
            for layer in range(mod.num_layers):
                lin_in = inp if layer == 0 else h * dirs
                macs += dirs * seq_len * 3 * (lin_in * h + h * h)

    return {
        "params": int(total_params),
        "macs": int(macs),
        "kb_fp32": round(bytes_fp32 / 1024.0, 3),
        "kb_fp16": round(bytes_fp16 / 1024.0, 3),
        "kb_int8": round(bytes_int8 / 1024.0, 3),
        "kb_int4": round(bytes_int4 / 1024.0, 3),
        "bytes_int8": int(bytes_int8),
        "bytes_int4": int(bytes_int4),
    }


def apply_ptq_weights(model: nn.Module, bits: int = 8) -> nn.Module:
    """Return a BN-folded copy with symmetric per-channel quantized weights (INT8 or INT4)."""
    m = model.fold_bn() if hasattr(model, "fold_bn") else copy.deepcopy(model).eval()
    set_qat_bits(m, None)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if p.ndim >= 2:
                q, sc = quantize_tensor_per_channel(p.detach().cpu().numpy(), bits=bits)
                dq = dequantize_tensor_per_channel(q, sc)
                p.copy_(torch.from_numpy(dq).to(p.device))
    return m


def apply_fp16_weights(model: nn.Module) -> nn.Module:
    """Return a BN-folded copy with FP16 round-tripped weights for exact FP16 accuracy evaluation."""
    m = model.fold_bn() if hasattr(model, "fold_bn") else copy.deepcopy(model).eval()
    set_qat_bits(m, None)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(p.half().float())
    return m
