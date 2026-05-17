"""端到端 SMD 异常检测模型（半监督重构版）。

forward(window) -> recon_window  (相同形状)
"""
from __future__ import annotations

import torch
import torch.nn as nn
from omegaconf import DictConfig

from .head import ReconstructionHead
from .llm_wrapper import LLMWrapper
from .patch_tst import PatchTSTEncoder
from .projector import Projector


def _unpatchify(patches: torch.Tensor, patch_len: int, stride: int, window_size: int) -> torch.Tensor:
    """patches: (B, N, P, C) → (B, W, C)  via overlap-add 平均。"""
    b, n, p, c = patches.shape
    assert p == patch_len
    out = patches.new_zeros((b, window_size, c))
    cnt = patches.new_zeros((b, window_size, 1))
    for i in range(n):
        s = i * stride
        e = s + patch_len
        out[:, s:e] += patches[:, i]
        cnt[:, s:e] += 1.0
    return out / cnt.clamp(min=1.0)


class AnomalyModel(nn.Module):
    def __init__(self, cfg: DictConfig, load_llm: bool = True):
        super().__init__()
        self.cfg = cfg

        self.extractor = PatchTSTEncoder(
            n_features=cfg.data.n_features,
            window_size=cfg.data.window_size,
            patch_len=cfg.patch_tst.patch_len,
            stride=cfg.patch_tst.stride,
            d_model=cfg.patch_tst.d_model,
            n_heads=cfg.patch_tst.n_heads,
            n_layers=cfg.patch_tst.n_layers,
            d_ff=cfg.patch_tst.d_ff,
            dropout=cfg.patch_tst.dropout,
            channel_independence=cfg.patch_tst.channel_independence,
        )

        self.projector = Projector(
            d_model=cfg.patch_tst.d_model,
            llm_hidden=cfg.projector.llm_hidden,
            hidden_dim=cfg.projector.hidden_dim,
            channel_pool=cfg.projector.channel_pool,
        )

        self.llm: LLMWrapper | None = LLMWrapper(cfg.llm) if load_llm else None

        self.head = ReconstructionHead(
            llm_hidden=cfg.projector.llm_hidden,
            patch_len=cfg.patch_tst.patch_len,
            n_features=cfg.data.n_features,
        )

        # unpatchify 用
        self._patch_len = cfg.patch_tst.patch_len
        self._patch_stride = cfg.patch_tst.stride
        self._window_size = cfg.data.window_size

    def encode_to_soft_tokens(self, window: torch.Tensor) -> torch.Tensor:
        feats = self.extractor(window)             # (B, C, N, d_model)
        return self.projector(feats)               # (B, N, llm_hidden)

    def forward(self, window: torch.Tensor) -> torch.Tensor:
        soft = self.encode_to_soft_tokens(window)
        if self.llm is None:
            h = soft                                 # dry-run: 跳过 LLM
        else:
            h = self.llm(soft)                       # (B, N, llm_hidden)
        patches = self.head(h)                        # (B, N, P, C)
        # 重构时也用 fp32 做 unpatchify，避免 bf16 数值不稳
        recon = _unpatchify(patches.float(), self._patch_len, self._patch_stride, self._window_size)
        return recon.to(window.dtype)                 # (B, W, C)

    def trainable_parameter_groups(self, lr_extractor: float, lr_llm: float):
        feat_params = (
            list(self.extractor.parameters())
            + list(self.projector.parameters())
            + list(self.head.parameters())
        )
        groups = [{"params": feat_params, "lr": lr_extractor}]
        if self.llm is not None:
            llm_params = [p for p in self.llm.parameters() if p.requires_grad]
            groups.append({"params": llm_params, "lr": lr_llm})
        return groups
