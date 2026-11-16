"""Shared temporal pooling and classification heads for DINOv3 clip sequences."""

from __future__ import annotations

import torch
import torch.nn as nn


class GatedAttnPool(nn.Module):
    def __init__(self, dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh())
        self.gate = nn.Sequential(nn.Linear(dim, hidden), nn.Sigmoid())
        self.score = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.score(self.proj(x) * self.gate(x))
        alpha = torch.softmax(w, dim=1)
        return (x * alpha).sum(dim=1)


class TemporalClassifier(nn.Module):
    """Unified temporal head supporting MeanPool, AttnPool, BiGRU, Transformer, and Residual variants."""

    def __init__(
        self,
        in_dim: int,
        head_type: str = "res_bigru",
        hidden_dim: int = 256,
        num_frames: int = 10,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.head_type = head_type
        self.in_norm = nn.LayerNorm(in_dim)
        self.is_residual = head_type in {"res_bigru", "res_attn"}

        if self.is_residual:
            self.skip_bin = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, 1))
            self.skip_beh = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, 8))
            t_dim = 64
            self.t_proj = nn.Sequential(
                nn.Linear(in_dim * 2, t_dim),
                nn.LayerNorm(t_dim),
                nn.GELU(),
                nn.Dropout(0.45),
            )
            if head_type == "res_bigru":
                self.t_seq = nn.GRU(t_dim, t_dim, num_layers=1, batch_first=True, bidirectional=True)
                seq_out = t_dim * 2
            else:
                self.pos_emb = nn.Parameter(torch.zeros(1, num_frames, t_dim))
                nn.init.trunc_normal_(self.pos_emb, std=0.02)
                enc_layer = nn.TransformerEncoderLayer(
                    d_model=t_dim,
                    nhead=4,
                    dim_feedforward=t_dim * 2,
                    dropout=0.3,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                self.t_seq = nn.TransformerEncoder(enc_layer, num_layers=1)
                seq_out = t_dim
            self.t_pool = GatedAttnPool(seq_out, hidden=64)
            self.t_bin = nn.Sequential(nn.Dropout(0.45), nn.Linear(seq_out * 2, 1))
            self.t_beh = nn.Sequential(nn.Dropout(0.45), nn.Linear(seq_out * 2, 8))
            self.res_scale = nn.Parameter(torch.tensor(0.5))
            return

        if head_type == "mean":
            self.proj = None
            feat_dim = in_dim
        elif head_type == "attn_pool":
            self.proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout))
            self.pool = GatedAttnPool(hidden_dim, hidden=128)
            feat_dim = hidden_dim * 2
        elif head_type == "bigru_delta":
            self.proj = nn.Sequential(
                nn.Linear(in_dim * 2, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout)
            )
            self.gru = nn.GRU(hidden_dim, hidden_dim // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
            self.pool = GatedAttnPool(hidden_dim, hidden=128)
            feat_dim = hidden_dim * 2
        elif head_type == "transformer":
            self.proj = nn.Sequential(
                nn.Linear(in_dim * 2, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout)
            )
            self.cls_tok = nn.Parameter(torch.zeros(1, 1, hidden_dim))
            self.pos_emb = nn.Parameter(torch.zeros(1, num_frames + 1, hidden_dim))
            nn.init.trunc_normal_(self.cls_tok, std=0.02)
            nn.init.trunc_normal_(self.pos_emb, std=0.02)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=4,
                dim_feedforward=hidden_dim * 2,
                dropout=0.2,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
            self.pool = GatedAttnPool(hidden_dim, hidden=128)
            feat_dim = hidden_dim * 2
        else:
            raise ValueError(f"Unknown head_type: {head_type}")

        self.head_bin = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim, 1))
        self.head_beh = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim, 8))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.in_norm(x)
        if self.is_residual:
            x_mean = x.mean(dim=1)
            lb_skip = self.skip_bin(x_mean).squeeze(-1)
            lbeh_skip = self.skip_beh(x_mean)

            delta = torch.zeros_like(x)
            delta[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
            seq = self.t_proj(torch.cat([x, delta], dim=-1))
            if self.head_type == "res_bigru":
                seq, _ = self.t_seq(seq)
            else:
                seq = self.t_seq(seq + self.pos_emb[:, : seq.shape[1], :])
            t_feat = torch.cat([seq.mean(dim=1), self.t_pool(seq)], dim=-1)
            lb = lb_skip + self.res_scale * self.t_bin(t_feat).squeeze(-1)
            lbeh = lbeh_skip + self.res_scale * self.t_beh(t_feat)
            return lb, lbeh

        if self.head_type == "mean":
            h = x.mean(dim=1)
        elif self.head_type == "attn_pool":
            seq = self.proj(x)
            h = torch.cat([seq.mean(dim=1), self.pool(seq)], dim=-1)
        elif self.head_type == "bigru_delta":
            delta = torch.zeros_like(x)
            delta[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
            seq = self.proj(torch.cat([x, delta], dim=-1))
            seq, _ = self.gru(seq)
            h = torch.cat([seq.mean(dim=1), self.pool(seq)], dim=-1)
        else:
            delta = torch.zeros_like(x)
            delta[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
            seq = self.proj(torch.cat([x, delta], dim=-1))
            b = seq.shape[0]
            seq = torch.cat([self.cls_tok.expand(b, -1, -1), seq], dim=1)
            seq = seq + self.pos_emb[:, : seq.shape[1], :]
            enc = self.encoder(seq)
            h = torch.cat([enc[:, 0, :], self.pool(enc[:, 1:, :])], dim=-1)

        return self.head_bin(h).squeeze(-1), self.head_beh(h)
