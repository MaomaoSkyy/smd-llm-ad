"""accelerate 风格的训练循环骨架。

本轮只把框架写出来，能跑通 fit 的最小路径。具体 metric 接入、ckpt 策略、
EMA 等后续轮次再补。

用法:
    trainer = Trainer(cfg, model, train_loader, val_loader)
    trainer.fit()
"""
from __future__ import annotations

from pathlib import Path

import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from ..utils.logger import get_logger
from .loss import build_loss


class Trainer:
    def __init__(
        self,
        cfg: DictConfig,
        model: torch.nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
    ):
        from accelerate import Accelerator
        from torch.utils.tensorboard import SummaryWriter

        self.cfg = cfg
        self.logger = get_logger("trainer", log_file=Path(cfg.log_dir) / "train.log")
        self.tb: SummaryWriter | None = None  # 主进程上 prepare 之后再建

        precision_map = {"bf16": "bf16", "fp16": "fp16", "fp32": "no"}
        self.accelerator = Accelerator(
            mixed_precision=precision_map[cfg.train.precision],
            gradient_accumulation_steps=cfg.train.grad_accum,
        )

        # optimizer / scheduler
        param_groups = model.trainable_parameter_groups(
            lr_extractor=cfg.train.lr_extractor,
            lr_llm=cfg.train.lr_llm,
        )
        self.optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.train.weight_decay)

        total_steps = max(1, len(train_loader) * cfg.train.epochs // max(1, cfg.train.grad_accum))
        warmup_steps = int(total_steps * cfg.train.warmup_ratio)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lambda s: min(1.0, s / max(1, warmup_steps)) * max(0.0, 1 - max(0, s - warmup_steps) / max(1, total_steps - warmup_steps)),
        )

        self.loss_fn = build_loss(
            cfg.train.loss,
            reduction=getattr(cfg.train, "recon_reduction", "mean"),
            focal_gamma=getattr(cfg.train, "focal_gamma", 2.0),
            class_weights=getattr(cfg.train, "class_weights", None),
        )

        (self.model, self.optimizer, self.train_loader, self.scheduler) = self.accelerator.prepare(
            model, self.optimizer, train_loader, self.scheduler
        )
        self.val_loader = self.accelerator.prepare(val_loader) if val_loader is not None else None

        self.global_step = 0

        # TensorBoard 只在主进程开
        if self.accelerator.is_main_process:
            from torch.utils.tensorboard import SummaryWriter
            tb_dir = Path(cfg.log_dir) / "tb"
            tb_dir.mkdir(parents=True, exist_ok=True)
            self.tb = SummaryWriter(log_dir=str(tb_dir))

    def fit(self) -> None:
        for epoch in range(self.cfg.train.epochs):
            self._train_epoch(epoch)
            if self.val_loader is not None and (epoch + 1) % self.cfg.train.eval_every_epoch == 0:
                metrics = self.evaluate(self.val_loader)
                self.logger.info(f"[epoch {epoch}] val={metrics}")
                if self.tb is not None:
                    for k, v in metrics.items():
                        self.tb.add_scalar(f"val/{k}", v, epoch)
            if (epoch + 1) % self.cfg.train.save_every_epoch == 0:
                self._save(epoch)
        if self.tb is not None:
            self.tb.close()

    def _train_epoch(self, epoch: int) -> None:
        self.model.train()
        for step, batch in enumerate(self.train_loader):
            with self.accelerator.accumulate(self.model):
                window = batch["window"]
                recon = self.model(window)
                loss = self.loss_fn(recon, window)
                self.accelerator.backward(loss)
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()

            if self.accelerator.sync_gradients:
                self.global_step += 1
                if self.global_step % self.cfg.train.log_every == 0:
                    cur_lr = self.scheduler.get_last_lr()[0]
                    self.logger.info(
                        f"epoch={epoch} step={self.global_step} loss={loss.item():.4f} lr={cur_lr:.2e}"
                    )
                    if self.tb is not None:
                        self.tb.add_scalar("train/loss", loss.item(), self.global_step)
                        self.tb.add_scalar("train/lr", cur_lr, self.global_step)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> dict:
        """训练循环里轻量级 val：返回平均重构误差。完整 best-F1 阈值扫描在 scripts/evaluate.py 里做。"""
        self.model.eval()
        total, n = 0.0, 0
        for batch in loader:
            window = batch["window"]
            recon = self.model(window)
            err = ((recon.float() - window.float()) ** 2).mean()
            total += err.item() * window.size(0)
            n += window.size(0)
        return {"val_mse": total / max(1, n)}

    def _save(self, epoch: int) -> None:
        if not self.accelerator.is_main_process:
            return
        save_dir = Path(self.cfg.train.save_dir) / f"epoch_{epoch}"
        save_dir.mkdir(parents=True, exist_ok=True)
        unwrapped = self.accelerator.unwrap_model(self.model)
        # 特征侧
        torch.save(
            {
                "extractor": unwrapped.extractor.state_dict(),
                "projector": unwrapped.projector.state_dict(),
                "head": unwrapped.head.state_dict(),
            },
            save_dir / "extractor_projector_head.pt",
        )
        # LoRA adapter
        if unwrapped.llm is not None:
            unwrapped.llm.model.save_pretrained(save_dir / "lora")
        self.logger.info(f"saved checkpoint to {save_dir}")
