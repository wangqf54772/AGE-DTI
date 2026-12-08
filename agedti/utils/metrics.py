from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_classification_metrics(y_true, y_score, threshold: float = 0.5) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    y_pred = (y_score >= threshold).astype(int)

    out: Dict[str, float] = {}
    if len(np.unique(y_true)) > 1:
        out["auc"] = float(roc_auc_score(y_true, y_score))
        out["aupr"] = float(average_precision_score(y_true, y_score))
    else:
        out["auc"] = float("nan")
        out["aupr"] = float("nan")
    out["acc"] = float(accuracy_score(y_true, y_pred))
    out["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    out["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    out["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
    return out


def select_best_threshold_by_f1(y_true, y_score, default_threshold: float = 0.5) -> Tuple[float, Dict[str, float]]:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    if len(np.unique(y_true)) < 2:
        return float(default_threshold), binary_classification_metrics(y_true, y_score, default_threshold)

    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    if len(thresholds) == 0:
        return float(default_threshold), binary_classification_metrics(y_true, y_score, default_threshold)

    precision = precision[:-1]
    recall = recall[:-1]
    f1_values = 2.0 * precision * recall / (precision + recall + 1e-12)
    best_threshold = float(thresholds[int(np.argmax(f1_values))])
    return best_threshold, binary_classification_metrics(y_true, y_score, best_threshold)


def format_metrics(metrics: Dict[str, float]) -> str:
    keys = ["auc", "aupr", "acc", "f1", "precision", "recall"]
    return " | ".join(f"{k}: {metrics.get(k, float('nan')):.4f}" for k in keys)
