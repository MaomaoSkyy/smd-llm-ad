"""Phase A 占位：用 SMD 训练集对 PatchTST 做 masked reconstruction self-supervised 预训练。

本轮先留 stub，后续轮次填充。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import get_logger, load_config  # noqa: E402


def main() -> None:
    cfg = load_config("configs/default.yaml", overrides=sys.argv[1:])
    logger = get_logger("pretrain_extractor", log_file=Path(cfg.log_dir) / "pretrain.log")
    logger.info("Phase A pretraining is not implemented yet. Skipping.")
    raise NotImplementedError("PatchTST masked-reconstruction pretraining will be added in a later round.")


if __name__ == "__main__":
    main()
