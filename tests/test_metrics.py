"""Tests for RUL regression metrics and NASA asymmetric scoring."""

from __future__ import annotations

import math

import numpy as np
import pytest

from turbofan_pdm.models.metrics import (
    evaluate_predictions,
    mae,
    nasa_asymmetric_mean,
    nasa_asymmetric_score,
    rmse,
)


def test_rmse_and_mae() -> None:
    y_true = np.array([10.0, 20.0, 30.0])
    y_pred = np.array([12.0, 18.0, 34.0])
    # Errors: +2, -2, +4 -> squared mean = (4+4+16)/3 = 8.0
    assert math.isclose(rmse(y_true, y_pred), math.sqrt(8.0), rel_tol=1e-9)
    assert math.isclose(mae(y_true, y_pred), 8.0 / 3.0, rel_tol=1e-9)


def test_nasa_asymmetric_score_penalizes_late_predictions_more() -> None:
    y_true = np.array([50.0])
    assert math.isclose(nasa_asymmetric_score(y_true, np.array([50.0])), 0.0, abs_tol=1e-12)

    early_score = nasa_asymmetric_score(y_true, np.array([30.0]))  # d = -20
    late_score = nasa_asymmetric_score(y_true, np.array([70.0]))  # d = +20
    assert math.isclose(early_score, math.exp(20.0 / 13.0) - 1.0, rel_tol=1e-9)
    assert math.isclose(late_score, math.exp(20.0 / 10.0) - 1.0, rel_tol=1e-9)
    assert late_score > early_score

    mean_score = nasa_asymmetric_mean(np.array([50.0, 50.0]), np.array([30.0, 70.0]))
    assert math.isclose(mean_score, 0.5 * (early_score + late_score), rel_tol=1e-9)


def test_metrics_validate_inputs() -> None:
    with pytest.raises(ValueError, match="empty"):
        rmse([], [])
    with pytest.raises(ValueError, match="Shape mismatch"):
        nasa_asymmetric_score([1.0, 2.0], [1.0])

    summary = evaluate_predictions([10.0, 20.0], [10.0, 25.0])
    assert set(summary) == {"rmse", "mae", "nasa_score", "nasa_mean"}
