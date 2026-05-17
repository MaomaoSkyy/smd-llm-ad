"""仅依赖训练集统计量的标准化变换。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class Normalizer:
    def __init__(self, mode: str = "zscore", eps: float = 1e-8):
        assert mode in ("zscore", "minmax"), f"unknown normalize mode: {mode}"
        self.mode = mode
        self.eps = eps
        self.stats: dict[str, np.ndarray] = {}

    def fit(self, x: np.ndarray) -> None:
        if self.mode == "zscore":
            self.stats["mean"] = x.mean(axis=0)
            self.stats["std"] = x.std(axis=0)
        else:
            self.stats["min"] = x.min(axis=0)
            self.stats["max"] = x.max(axis=0)

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mode == "zscore":
            return (x - self.stats["mean"]) / (self.stats["std"] + self.eps)
        return (x - self.stats["min"]) / (self.stats["max"] - self.stats["min"] + self.eps)

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        self.fit(x)
        return self.transform(x)

    def save(self, path: str | Path) -> None:
        payload = {"mode": self.mode, "stats": {k: v.tolist() for k, v in self.stats.items()}}
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Normalizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        obj = cls(mode=payload["mode"])
        obj.stats = {k: np.asarray(v, dtype=np.float32) for k, v in payload["stats"].items()}
        return obj
