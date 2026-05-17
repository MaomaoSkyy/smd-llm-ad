"""加载 YAML 配置并把 defaults 引用展开成一个扁平 OmegaConf。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf


def load_config(path: str | Path, overrides: list[str] | None = None) -> DictConfig:
    path = Path(path)
    root = path.parent
    raw = OmegaConf.load(path)

    defaults = raw.pop("defaults", None)
    if defaults is not None:
        merged: dict[str, Any] = {}
        for key, rel in defaults.items():
            merged[key] = OmegaConf.load(root / rel)
        raw = OmegaConf.merge(OmegaConf.create(merged), raw)

    if overrides:
        raw = OmegaConf.merge(raw, OmegaConf.from_dotlist(overrides))

    return raw


def save_config(cfg: DictConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, path)
