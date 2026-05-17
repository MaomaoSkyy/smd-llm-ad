"""输出头。

- ClassificationHead: 旧的二分类头（保留备用，当前 pipeline 不再用）
- ReconstructionHead:  把 LLM 在 soft token 位置的 hidden 还原成原始时序 patch
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ClassificationHead(nn.Module):
    def __init__(self, llm_hidden: int, hidden_dim: int = 512, num_classes: int = 2, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(llm_hidden),
            nn.Linear(llm_hidden, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReconstructionHead(nn.Module):
    """把每个 soft token 的 hidden state 解回一个 patch (patch_len * n_features 维)。

    Input:  (B, N, llm_hidden)
    Output: (B, N, patch_len, n_features)
    """

    def __init__(
        self,
        llm_hidden: int,
        patch_len: int,
        n_features: int,
        hidden_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.patch_len = patch_len
        self.n_features = n_features
        self.net = nn.Sequential(
            nn.LayerNorm(llm_hidden),
            nn.Linear(llm_hidden, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, patch_len * n_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        out = self.net(x)                                         # (B, N, P*C)
        return out.reshape(b, n, self.patch_len, self.n_features)  # (B, N, P, C)
