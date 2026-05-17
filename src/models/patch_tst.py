"""PatchTST encoder (channel-independent).

Input:  (B, W, C)            -- W = window_size, C = n_features
Output: (B, C, N, d_model)   -- N = patch count
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class _PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class PatchTSTEncoder(nn.Module):
    def __init__(
        self,
        n_features: int,
        window_size: int,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 128,
        n_heads: int = 8,
        n_layers: int = 3,
        d_ff: int = 256,
        dropout: float = 0.1,
        channel_independence: bool = True,
    ):
        super().__init__()
        self.n_features = n_features
        self.window_size = window_size
        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model
        self.channel_independence = channel_independence

        if window_size < patch_len:
            raise ValueError(f"window_size ({window_size}) < patch_len ({patch_len})")
        self.n_patches = (window_size - patch_len) // stride + 1

        self.patch_proj = nn.Linear(patch_len, d_model)
        self.pos_enc = _PositionalEncoding(d_model, max_len=self.n_patches + 8)
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, W, C) -> (B, C, N, patch_len)
        b, w, c = x.shape
        x = x.transpose(1, 2)                                       # (B, C, W)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)  # (B, C, N, patch_len)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, w, c = x.shape
        assert c == self.n_features and w == self.window_size, \
            f"expect (_, {self.window_size}, {self.n_features}), got {x.shape}"

        patches = self._patchify(x)                                 # (B, C, N, patch_len)
        n_patches = patches.size(2)

        # channel-independence: flatten (B, C) into batch dim
        h = patches.reshape(b * c, n_patches, self.patch_len)       # (B*C, N, patch_len)
        h = self.patch_proj(h)                                       # (B*C, N, d_model)
        h = self.pos_enc(h)
        h = self.dropout(h)
        h = self.encoder(h)                                          # (B*C, N, d_model)
        h = self.norm(h)
        h = h.reshape(b, c, n_patches, self.d_model)                # (B, C, N, d_model)
        return h
