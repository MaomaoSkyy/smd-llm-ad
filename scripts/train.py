"""联合训练入口。

用法:
    accelerate launch scripts/train.py
    accelerate launch --num_processes=2 scripts/train.py train.batch_size=4
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from torch.utils.data import DataLoader

from src.data import SMDDataset                       # noqa: E402
from src.models import AnomalyModel                   # noqa: E402
from src.training import Trainer                      # noqa: E402
from src.utils import get_logger, load_config, set_seed  # noqa: E402


def build_loaders(cfg):
    train_ds = SMDDataset(
        processed_dir=cfg.data.processed_dir,
        split="train",
        window_size=cfg.data.window_size,
        stride=cfg.data.stride_train,
        machines=cfg.data.machines,
        val_ratio=cfg.data.val_ratio,
    )
    val_ds = SMDDataset(
        processed_dir=cfg.data.processed_dir,
        split="val",
        window_size=cfg.data.window_size,
        stride=cfg.data.stride_eval,
        machines=cfg.data.machines,
        val_ratio=cfg.data.val_ratio,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader


def main() -> None:
    cfg = load_config("configs/default.yaml", overrides=sys.argv[1:])
    set_seed(cfg.seed)
    logger = get_logger("train", log_file=Path(cfg.log_dir) / "train.log")

    train_loader, val_loader = build_loaders(cfg)
    logger.info(f"train={len(train_loader.dataset)} samples  val={len(val_loader.dataset)} samples")

    model = AnomalyModel(cfg, load_llm=True)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"trainable params = {n_trainable/1e6:.2f}M")

    trainer = Trainer(cfg, model, train_loader, val_loader)
    trainer.fit()


if __name__ == "__main__":
    main()
