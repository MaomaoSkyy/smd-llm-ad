"""把 SMD 的原始 .txt 转成标准化 .npy。

输入目录结构 (raw_dir):
    train/machine-1-1.txt        # 每行 38 个浮点，逗号分隔
    test/machine-1-1.txt
    test_label/machine-1-1.txt   # 每行 1 个 0/1

输出目录结构 (processed_dir):
    machine-1-1/
        train.npy           # (T_train, 38) float32, 已 z-score
        test.npy            # (T_test, 38)  float32, 用 train 的统计量做标准化
        test_label.npy      # (T_test,)     int8
        stats.json          # Normalizer 状态
    machines.json           # 列出所有 machine 名
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .transforms import Normalizer


def _load_txt(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", dtype=np.float32)


def _load_label(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", dtype=np.int8).reshape(-1)


def list_machines(raw_dir: Path) -> list[str]:
    train_dir = raw_dir / "train"
    return sorted(p.stem for p in train_dir.glob("*.txt"))


def preprocess_smd(raw_dir: str | Path, processed_dir: str | Path, normalize: str = "zscore") -> list[str]:
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    machines = list_machines(raw_dir)
    for m in machines:
        out_dir = processed_dir / m
        out_dir.mkdir(parents=True, exist_ok=True)

        train = _load_txt(raw_dir / "train" / f"{m}.txt")
        test = _load_txt(raw_dir / "test" / f"{m}.txt")
        label = _load_label(raw_dir / "test_label" / f"{m}.txt")

        norm = Normalizer(mode=normalize)
        train = norm.fit_transform(train).astype(np.float32)
        test = norm.transform(test).astype(np.float32)

        np.save(out_dir / "train.npy", train)
        np.save(out_dir / "test.npy", test)
        np.save(out_dir / "test_label.npy", label)
        norm.save(out_dir / "stats.json")

    (processed_dir / "machines.json").write_text(json.dumps(machines), encoding="utf-8")
    return machines
