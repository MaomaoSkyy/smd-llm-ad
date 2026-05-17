"""在测试集上评估：用 per-timestep 重构误差 → 阈值扫描 best F1（含 point-adjust 版）。

用法:
    python scripts/evaluate.py
    python scripts/evaluate.py 'data.machines=[machine-1-1]'

约定:
    - 推理用 data.stride_eval 控制滑窗步长。当 stride_eval == window_size 时每个
      timestep 只属于一个窗口，最简单干净。如果用户故意设小于 window_size 让窗口
      重叠，本脚本会对重叠位置取 max 作为该 timestep 的最终分数。
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np                                                # noqa: E402
import torch                                                      # noqa: E402
from torch.utils.data import DataLoader                           # noqa: E402

from src.data import SMDDataset                                   # noqa: E402
from src.evaluation import best_f1_threshold                      # noqa: E402
from src.models import AnomalyModel                               # noqa: E402
from src.utils import get_logger, load_config, set_seed           # noqa: E402


def _find_latest_ckpt(save_dir: Path) -> Path | None:
    if not save_dir.exists():
        return None
    epochs = sorted(save_dir.glob("epoch_*"), key=lambda p: int(p.name.split("_")[1]))
    return epochs[-1] if epochs else None


def _load_ckpt(model: AnomalyModel, ckpt_dir: Path, logger) -> None:
    feat_path = ckpt_dir / "extractor_projector_head.pt"
    if feat_path.exists():
        state = torch.load(feat_path, map_location="cpu")
        model.extractor.load_state_dict(state["extractor"])
        model.projector.load_state_dict(state["projector"])
        model.head.load_state_dict(state["head"])
        logger.info(f"loaded extractor/projector/head from {feat_path}")
    else:
        logger.warning(f"{feat_path} 不存在，extractor/projector/head 用随机权重")

    lora_safetensors = ckpt_dir / "lora" / "adapter_model.safetensors"
    if lora_safetensors.exists() and model.llm is not None:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        state = load_file(str(lora_safetensors))
        # set_peft_model_state_dict 自动把保存的 ".lora_A.weight" 映射到运行时的 ".lora_A.default.weight"
        res = set_peft_model_state_dict(model.llm.model, state, adapter_name="default")
        if hasattr(res, "unexpected_keys") and res.unexpected_keys:
            logger.warning(f"unexpected LoRA keys: {res.unexpected_keys[:3]}")
        logger.info(f"loaded LoRA adapter from {lora_safetensors}")
    elif model.llm is not None:
        logger.warning(f"{lora_safetensors} 不存在，LoRA 用随机权重")


@torch.no_grad()
def collect_scores(model, loader, device, window_size, processed_dir, machines):
    """对每台 machine, 构造长度 = test 序列长度的 score 序列和 label 序列。
    每个窗口贡献 (start..start+W) 段的 per-timestep MSE。重叠位置取 max。
    """
    # 每台机器一个 (T,) score 和 (T,) label
    machine_scores: dict[str, np.ndarray] = {}
    machine_counts: dict[str, np.ndarray] = {}
    machine_labels: dict[str, np.ndarray] = {}
    for m in machines:
        lbl = np.load(Path(processed_dir) / m / "test_label.npy")
        machine_labels[m] = lbl.astype(np.int8)
        machine_scores[m] = np.full(len(lbl), -np.inf, dtype=np.float32)
        machine_counts[m] = np.zeros(len(lbl), dtype=np.int32)

    model.eval()
    # 训练时 accelerator 用 bf16 autocast；evaluate 要手动开，否则 Qwen bf16 权重和 fp32 输入会 dtype mismatch
    autocast_dtype = torch.bfloat16
    use_autocast = (device == "cuda" or (hasattr(device, "type") and device.type == "cuda"))
    for batch in loader:
        window = batch["window"].to(device)                        # (B, W, C)
        ctx = torch.autocast(device_type="cuda", dtype=autocast_dtype) if use_autocast else torch.cuda.amp.autocast(enabled=False)
        with ctx:
            recon = model(window)                                  # (B, W, C)
        per_t_err = ((recon.float() - window.float()) ** 2).mean(dim=-1).cpu().numpy()  # (B, W)

        machine_names = batch["machine"]                            # list[str]
        starts = batch["start"].cpu().numpy().tolist()              # list[int]
        for i, (mn, s) in enumerate(zip(machine_names, starts)):
            seg = per_t_err[i]                                      # (W,)
            cur = machine_scores[mn][s : s + window_size]
            machine_scores[mn][s : s + window_size] = np.maximum(cur, seg)
            machine_counts[mn][s : s + window_size] += 1
    return machine_scores, machine_labels, machine_counts


def main() -> None:
    cfg = load_config("configs/default.yaml", overrides=sys.argv[1:])
    set_seed(cfg.seed)
    logger = get_logger("evaluate", log_file=Path(cfg.log_dir) / "evaluate.log")

    test_ds = SMDDataset(
        processed_dir=cfg.data.processed_dir,
        split="test",
        window_size=cfg.data.window_size,
        stride=cfg.data.stride_eval,
        machines=cfg.data.machines,
    )
    loader = DataLoader(test_ds, batch_size=cfg.train.batch_size, num_workers=cfg.data.num_workers)

    model = AnomalyModel(cfg, load_llm=True)
    ckpt_root = Path(cfg.train.save_dir)
    ckpt_dir = _find_latest_ckpt(ckpt_root)
    if ckpt_dir is None:
        logger.warning(f"{ckpt_root} 下没找到 epoch_* ckpt，将用随机权重评估")
    else:
        logger.info(f"using ckpt: {ckpt_dir}")
        _load_ckpt(model, ckpt_dir, logger)
    model = model.to(cfg.device).eval()

    scores_per_m, labels_per_m, counts_per_m = collect_scores(
        model, loader, cfg.device, cfg.data.window_size, cfg.data.processed_dir, test_ds.machines
    )

    # 拼成全局序列（只取被覆盖到的时刻）
    all_scores, all_labels = [], []
    for m in test_ds.machines:
        mask = counts_per_m[m] > 0
        all_scores.append(scores_per_m[m][mask])
        all_labels.append(labels_per_m[m][mask])
    y_score = np.concatenate(all_scores)
    y_true = np.concatenate(all_labels)
    logger.info(f"total timesteps covered: {len(y_true)},  anomaly ratio = {y_true.mean():.4f}")

    # ====== 1. 全局阈值（baseline，已知对异质机器不公平） ======
    raw = best_f1_threshold(y_true, y_score, n_thresholds=200, point_adjusted=False)
    adj = best_f1_threshold(y_true, y_score, n_thresholds=200, point_adjusted=True)
    logger.info(f"GLOBAL best-F1 (raw):           {raw}")
    logger.info(f"GLOBAL best-F1 (point-adjust):  {adj}")

    # ====== 2. Per-machine 各自扫阈值，再加权平均（SMD 论文标准）======
    per_machine: list[tuple[str, dict, dict, int]] = []
    for m in test_ds.machines:
        mask = counts_per_m[m] > 0
        yt = labels_per_m[m][mask]
        ys = scores_per_m[m][mask]
        if yt.sum() == 0:
            logger.info(f"  [{m}] 无异常标签，跳过")
            continue
        r = best_f1_threshold(yt, ys, n_thresholds=200, point_adjusted=False)
        a = best_f1_threshold(yt, ys, n_thresholds=200, point_adjusted=True)
        per_machine.append((m, r, a, int(yt.sum())))
        logger.info(
            f"  [{m}] anom={int(yt.sum())}/{len(yt)}  "
            f"raw F1={r['f1']:.3f} AUROC={r['auroc']:.3f} | adj F1={a['f1']:.3f}"
        )

    if per_machine:
        # 简单平均
        avg_raw_f1 = float(np.mean([r["f1"] for _, r, _, _ in per_machine]))
        avg_adj_f1 = float(np.mean([a["f1"] for _, _, a, _ in per_machine]))
        avg_auroc = float(np.mean([r["auroc"] for _, r, _, _ in per_machine]))
        # 按异常数加权（也常报）
        weights = np.array([w for _, _, _, w in per_machine], dtype=float)
        weights /= weights.sum()
        w_raw_f1 = float(np.sum([r["f1"] * w for (_, r, _, _), w in zip(per_machine, weights)]))
        w_adj_f1 = float(np.sum([a["f1"] * w for (_, _, a, _), w in zip(per_machine, weights)]))
        logger.info(f"PER-MACHINE avg     raw F1 = {avg_raw_f1:.4f}  adj F1 = {avg_adj_f1:.4f}  AUROC = {avg_auroc:.4f}")
        logger.info(f"PER-MACHINE weighted raw F1 = {w_raw_f1:.4f}  adj F1 = {w_adj_f1:.4f}")


if __name__ == "__main__":
    main()
