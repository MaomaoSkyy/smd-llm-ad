"""二分类异常检测指标 + point-adjust 修正。

Point-adjust 约定 (Su et al., 2019, OmniAnomaly):
    若 ground-truth 中存在一段连续异常 [s, e]，且预测在 [s, e] 内有任何一点为 1，
    则把 [s, e] 全段视作被检出 (pred[s:e+1] = 1)。
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    try:
        return float(roc_auc_score(y, s))
    except ValueError:
        return float("nan")


def _safe_ap(y: np.ndarray, s: np.ndarray) -> float:
    try:
        return float(average_precision_score(y, s))
    except ValueError:
        return float("nan")


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray | None = None) -> dict:
    out = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_score is not None:
        out["auroc"] = _safe_auc(y_true, y_score)
        out["auprc"] = _safe_ap(y_true, y_score)
    return out


def point_adjust(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    y_true = np.asarray(y_true).astype(int).reshape(-1)
    y_pred = np.asarray(y_pred).astype(int).reshape(-1).copy()
    n = len(y_true)
    i = 0
    while i < n:
        if y_true[i] == 1:
            j = i
            while j < n and y_true[j] == 1:
                j += 1
            if y_pred[i:j].any():
                y_pred[i:j] = 1
            i = j
        else:
            i += 1
    return y_pred


def adjusted_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray | None = None) -> dict:
    adj = point_adjust(y_true, y_pred)
    out = binary_metrics(y_true, adj, y_score)
    return {f"adj_{k}": v for k, v in out.items()}


def best_f1_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_thresholds: int = 200,
    point_adjusted: bool = False,
) -> dict:
    """在 y_score 的分位数序列上扫描阈值，返回 best F1 对应的 threshold 与指标。"""
    y_true = np.asarray(y_true).astype(int).reshape(-1)
    y_score = np.asarray(y_score).astype(float).reshape(-1)
    assert y_true.shape == y_score.shape, (y_true.shape, y_score.shape)

    qs = np.linspace(0.0, 1.0, n_thresholds + 2)[1:-1]
    thresholds = np.unique(np.quantile(y_score, qs))

    best = {"f1": -1.0, "threshold": float("nan"), "precision": 0.0, "recall": 0.0}
    for t in thresholds:
        pred = (y_score >= t).astype(int)
        if point_adjusted:
            pred = point_adjust(y_true, pred)
        m = binary_metrics(y_true, pred)
        if m["f1"] > best["f1"]:
            best = {"f1": m["f1"], "precision": m["precision"], "recall": m["recall"], "threshold": float(t)}
    best["auroc"] = _safe_auc(y_true, y_score)
    best["auprc"] = _safe_ap(y_true, y_score)
    return best
