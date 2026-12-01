"""Evaluation metrics for NASA C-MAPSS RUL regression."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def _as_float_array(values: ArrayLike) -> np.ndarray:
    arr = np.asarray(values, dtype="float64").ravel()
    if arr.size == 0:
        raise ValueError("Metric input arrays cannot be empty.")
    return arr


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute Root Mean Squared Error."""
    yt = _as_float_array(y_true)
    yp = _as_float_array(y_pred)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}.")
    return float(np.sqrt(np.mean((yp - yt) ** 2)))


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute Mean Absolute Error."""
    yt = _as_float_array(y_true)
    yp = _as_float_array(y_pred)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}.")
    return float(np.mean(np.abs(yp - yt)))


def nasa_asymmetric_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute the PHM08 / NASA C-MAPSS asymmetric scoring function (sum over engines).

    Error d = y_pred - y_true:
      - early prediction (d < 0): exp(-d / 13) - 1
      - late prediction  (d >= 0): exp(d / 10) - 1
    Late predictions (overestimating RUL) are penalized more heavily than early ones.
    """
    yt = _as_float_array(y_true)
    yp = _as_float_array(y_pred)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}.")

    diff = yp - yt
    scores = np.where(diff < 0.0, np.exp(-diff / 13.0) - 1.0, np.exp(diff / 10.0) - 1.0)
    return float(np.sum(scores))


def nasa_asymmetric_mean(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute mean NASA asymmetric score per engine."""
    yt = _as_float_array(y_true)
    return float(nasa_asymmetric_score(yt, y_pred) / len(yt))


def evaluate_predictions(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    """Compute all RUL evaluation metrics."""
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "nasa_score": nasa_asymmetric_score(y_true, y_pred),
        "nasa_mean": nasa_asymmetric_mean(y_true, y_pred),
    }
