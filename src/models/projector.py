"""把 PatchTST 输出投影到 LLM embedding 空间，得到 N 个 soft tokens。

Input:  (B, C, N, d_model)
Output: (B, N, llm_hidden)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _AttentionChannelPool(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(d_model) * 0.02)
        self.scale = d_model ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, N, D) -> (B, N, D)
        # 在 C 维做加权聚合，权重由 (query · channel_feat) 决定
        attn = torch.einsum("bcnd,d->bcn", x, self.query) * self.scale   # (B, C, N)
        attn = attn.softmax(dim=1)
        return torch.einsum("bcn,bcnd->bnd", attn, x)


class Projector(nn.Module):
    def __init__(
        self,
        d_model: int,
        llm_hidden: int,
        hidden_dim: int = 512,
        channel_pool: str = "mean",
        dropout: float = 0.1,
    ):
        super().__init__()
        assert channel_pool in ("mean", "attention"), channel_pool
        self.channel_pool = channel_pool
        if channel_pool == "attention":
            self.pool = _AttentionChannelPool(d_model)

        self.proj = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, llm_hidden),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, N, D)
        if self.channel_pool == "mean":
            pooled = x.mean(dim=1)                                      # (B, N, D)
        else:
            pooled = self.pool(x)                                       # (B, N, D)
        return self.proj(pooled)                                        # (B, N, llm_hidden)
