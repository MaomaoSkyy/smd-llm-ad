from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """旧的分类 focal loss，保留备用。"""

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight if weight is not None else None, persistent=False)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, target, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


class ReconstructionLoss(nn.Module):
    """半监督重构损失，签名: (recon, target) -> scalar。"""

    def __init__(self, kind: str = "mse", reduction: str = "mean"):
        super().__init__()
        assert kind in ("mse", "l1", "smoothl1"), f"unknown recon loss: {kind}"
        assert reduction in ("mean", "sum"), reduction
        self.kind = kind
        self.reduction = reduction

    def forward(self, recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.kind == "mse":
            return F.mse_loss(recon, target, reduction=self.reduction)
        if self.kind == "l1":
            return F.l1_loss(recon, target, reduction=self.reduction)
        return F.smooth_l1_loss(recon, target, reduction=self.reduction)


def build_loss(name: str, **kwargs) -> nn.Module:
    if name in ("mse", "l1", "smoothl1"):
        return ReconstructionLoss(kind=name, reduction=kwargs.get("reduction", "mean"))
    if name == "ce":
        weight = kwargs.get("class_weights")
        weight = torch.tensor(weight, dtype=torch.float32) if weight else None
        return nn.CrossEntropyLoss(weight=weight)
    if name == "focal":
        weight = kwargs.get("class_weights")
        weight = torch.tensor(weight, dtype=torch.float32) if weight else None
        return FocalLoss(gamma=kwargs.get("focal_gamma", 2.0), weight=weight)
    raise ValueError(f"unknown loss: {name}")
