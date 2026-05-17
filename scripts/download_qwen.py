"""拉 Qwen2.5-7B-Instruct 到本地。

来源由 cfg.llm.source 选择: hf | modelscope | auto(先hf后modelscope)
用法:
    python scripts/download_qwen.py                                # 用 llm.yaml 里的 source
    python scripts/download_qwen.py llm.source=modelscope          # 临时切 modelscope
    HF_TOKEN=xxx python scripts/download_qwen.py llm.source=hf     # 走 HF
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import get_logger, load_config  # noqa: E402


def _try_hf(name: str, local_dir: Path, logger) -> bool:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        logger.warning("huggingface_hub 未安装")
        return False
    try:
        snapshot_download(
            repo_id=name,
            local_dir=str(local_dir),
            token=os.environ.get("HF_TOKEN"),
        )
        logger.info(f"HF 下载完成: {local_dir}")
        return True
    except Exception as e:                                # noqa: BLE001
        logger.warning(f"HF 下载失败: {e!r}")
        return False


def _try_modelscope(name: str, local_dir: Path, logger) -> bool:
    try:
        from modelscope import snapshot_download as ms_download
    except ImportError:
        logger.error("modelscope 未安装。pip install modelscope")
        return False
    try:
        ms_download(name, local_dir=str(local_dir))
        logger.info(f"ModelScope 下载完成: {local_dir}")
        return True
    except Exception as e:                                # noqa: BLE001
        logger.error(f"ModelScope 下载失败: {e!r}")
        return False


def main() -> None:
    cfg = load_config("configs/default.yaml", overrides=sys.argv[1:])
    logger = get_logger("download_qwen", log_file=Path(cfg.log_dir) / "download.log")

    name = cfg.llm.name
    local_dir = Path(cfg.llm.local_path).resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    source = getattr(cfg.llm, "source", "auto")

    logger.info(f"target  = {name}")
    logger.info(f"dest    = {local_dir}")
    logger.info(f"source  = {source}")

    if source == "hf":
        ok = _try_hf(name, local_dir, logger)
    elif source == "modelscope":
        ok = _try_modelscope(name, local_dir, logger)
    elif source == "auto":
        ok = _try_hf(name, local_dir, logger) or _try_modelscope(name, local_dir, logger)
    else:
        logger.error(f"未知 source: {source!r} (允许: hf | modelscope | auto)")
        sys.exit(2)

    if not ok:
        logger.error("下载失败，请检查网络或手动下载")
        sys.exit(1)


if __name__ == "__main__":
    main()
