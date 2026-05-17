"""SMD 滑窗 Dataset。

每个样本:
    window:  Tensor (window_size, n_features)
    label:   int  (整个窗口是否包含任何 anomaly)
    meta:    dict (machine, start_idx)  -- 评估用
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset

Split = Literal["train", "val", "test"]


class SMDDataset(Dataset):
    def __init__(
        self,
        processed_dir: str | Path,
        split: Split,
        window_size: int,
        stride: int,
        machines: list[str] | str = "all",
        val_ratio: float = 0.1,
    ):
        self.processed_dir = Path(processed_dir)
        self.split = split
        self.window_size = window_size
        self.stride = stride
        self.val_ratio = val_ratio

        if machines == "all":
            machines = json.loads((self.processed_dir / "machines.json").read_text(encoding="utf-8"))
        # CLI 传进来可能是 OmegaConf ListConfig，统一转 list
        self.machines = list(machines)

        self._series: list[np.ndarray] = []     # per-machine data
        self._labels: list[np.ndarray] = []     # per-machine labels (与 series 等长，train/val 用全 0)
        self._origins: list[str] = []           # 与 series 同长，记录 machine 名
        self._index: list[tuple[int, int]] = []  # (series_idx, start_idx)

        self._build()

    def _build(self) -> None:
        for m in self.machines:
            train_arr = np.load(self.processed_dir / m / "train.npy")
            if self.split in ("train", "val"):
                # train 切一段做 val
                cut = int(len(train_arr) * (1 - self.val_ratio))
                data = train_arr[:cut] if self.split == "train" else train_arr[cut:]
                label = np.zeros(len(data), dtype=np.int8)
            else:
                data = np.load(self.processed_dir / m / "test.npy")
                label = np.load(self.processed_dir / m / "test_label.npy")

            series_idx = len(self._series)
            self._series.append(data)
            self._labels.append(label)
            self._origins.append(m)

            n = len(data) - self.window_size + 1
            if n <= 0:
                continue
            for s in range(0, n, self.stride):
                self._index.append((series_idx, s))

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict:
        series_idx, start = self._index[idx]
        end = start + self.window_size
        x = self._series[series_idx][start:end]                 # (W, C)
        y_seq = self._labels[series_idx][start:end]              # (W,)
        label = int(y_seq.any())
        return {
            "window": torch.from_numpy(x).float(),
            "label": torch.tensor(label, dtype=torch.long),
            "label_seq": torch.from_numpy(y_seq.astype(np.int64)),
            "machine": self._origins[series_idx],
            "start": start,
        }
