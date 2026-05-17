"""把 SMD 的原始 .txt 转成标准化 .npy。

用法 (在服务器上):
    python scripts/preprocess_smd.py
    python scripts/preprocess_smd.py data.raw_dir=/somewhere/else
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import preprocess_smd          # noqa: E402
from src.utils import get_logger, load_config  # noqa: E402


def main() -> None:
    cfg = load_config("configs/default.yaml", overrides=sys.argv[1:])
    logger = get_logger("preprocess", log_file=Path(cfg.log_dir) / "preprocess.log")

    logger.info(f"raw_dir       = {cfg.data.raw_dir}")
    logger.info(f"processed_dir = {cfg.data.processed_dir}")
    logger.info(f"normalize     = {cfg.data.normalize}")

    machines = preprocess_smd(
        raw_dir=cfg.data.raw_dir,
        processed_dir=cfg.data.processed_dir,
        normalize=cfg.data.normalize,
    )
    logger.info(f"processed {len(machines)} machines: {machines[:5]}{' ...' if len(machines) > 5 else ''}")


if __name__ == "__main__":
    main()
