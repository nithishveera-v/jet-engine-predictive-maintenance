"""Cost-based decision threshold and threshold-dependent classification metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def cost_curve(
    y_true: np.ndarray,
    scores: np.ndarray,
    cost_fn: float,
    cost_fp: float,
    max_candidates: int = 300,
) -> pd.DataFrame:
    """Total cost at candidate thresholds (predict positive when score >= threshold).

    Candidates are score quantiles (capped at ``max_candidates``) plus one threshold above the
    maximum score, which corresponds to never raising an alarm.
    """
    y = np.asarray(y_true).astype(bool)
    s = np.asarray(scores, dtype="float64")
    if y.shape != s.shape or y.size == 0:
        raise ValueError("y_true and scores must be non-empty and the same length.")
    uniq = np.unique(s)
    if len(uniq) > max_candidates:
        uniq = np.unique(np.quantile(s, np.linspace(0.0, 1.0, max_candidates)))
    thresholds = np.append(uniq, np.nextafter(s.max(), np.inf))

    order = np.argsort(-s)
    s_sorted, y_sorted = s[order], y[order]
    cum_tp = np.cumsum(y_sorted)
    cum_pred = np.arange(1, len(s) + 1)
    n_pos = int(y.sum())
    # number predicted positive at threshold t = count(s >= t), via searchsorted on descending
    n_pred = np.searchsorted(-s_sorted, -thresholds, side="right")
    tp = np.where(n_pred > 0, cum_tp[np.maximum(n_pred - 1, 0)], 0)
    pred = np.where(n_pred > 0, cum_pred[np.maximum(n_pred - 1, 0)], 0)
    fp = pred - tp
    fn = n_pos - tp
    return pd.DataFrame(
        {
            "threshold": thresholds,
            "tp": tp.astype(int),
            "fp": fp.astype(int),
            "fn": fn.astype(int),
            "cost": cost_fn * fn + cost_fp * fp,
        }
    )


def cost_optimal_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    cost_fn: float,
    cost_fp: float,
    max_candidates: int = 300,
) -> tuple[float, pd.DataFrame]:
    """Threshold minimising ``cost_fn * FN + cost_fp * FP``; ties go to the higher threshold."""
    curve = cost_curve(y_true, scores, cost_fn, cost_fp, max_candidates)
    best = curve[curve["cost"] == curve["cost"].min()]["threshold"].max()
    return float(best), curve


def binary_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    cost_fn: float,
    cost_fp: float,
) -> dict[str, float]:
    """Precision, recall, F1, PR-AUC, confusion counts and cost at a given threshold."""
    y = np.asarray(y_true).astype(bool)
    s = np.asarray(scores, dtype="float64")
    pred = s >= threshold
    tp = int(np.sum(pred & y))
    fp = int(np.sum(pred & ~y))
    fn = int(np.sum(~pred & y))
    tn = int(np.sum(~pred & ~y))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    pr_auc = float(average_precision_score(y, s)) if y.any() else float("nan")
    n = len(y)
    return {
        "n": float(n),
        "n_positive": float(y.sum()),
        "prevalence": float(y.mean()),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "pr_auc": pr_auc,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
        "cost_per_row_eur": float((cost_fn * fn + cost_fp * fp) / n),
    }
