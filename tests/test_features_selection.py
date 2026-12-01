"""Tests for flat-sensor screening, correlation, and PCA."""

from __future__ import annotations

import numpy as np
import pandas as pd

from turbofan_pdm.features.selection import (
    compute_correlation_summary,
    detect_flat_sensors,
    drop_flat_sensors,
    fit_sensor_pca,
)


def test_flat_sensor_detection_and_removal() -> None:
    rng = np.random.default_rng(7)
    n = 200
    df = pd.DataFrame(
        {
            "sensor_1": np.full(n, 518.67),
            "sensor_2": np.linspace(641.0, 644.0, n) + rng.normal(0, 0.05, n),
            "sensor_3": np.linspace(1580.0, 1605.0, n) + rng.normal(0, 0.2, n),
            "sensor_5": np.full(n, 14.62),
        }
    )
    report = detect_flat_sensors(df, sensor_cols=["sensor_1", "sensor_2", "sensor_3", "sensor_5"])
    assert report.flat_sensors == ["sensor_1", "sensor_5"]
    assert report.informative_sensors == ["sensor_2", "sensor_3"]

    reduced = drop_flat_sensors(df, report.flat_sensors)
    assert list(reduced.columns) == ["sensor_2", "sensor_3"]


def test_correlation_and_pca() -> None:
    rng = np.random.default_rng(11)
    n = 300
    base = np.linspace(0, 10, n)
    df = pd.DataFrame(
        {
            "sensor_2": base + rng.normal(0, 0.01, n),
            "sensor_3": 2.0 * base + rng.normal(0, 0.01, n),
            "sensor_4": rng.normal(0, 1.0, n),
            "sensor_7": -base + rng.normal(0, 0.5, n),
        }
    )
    cols = ["sensor_2", "sensor_3", "sensor_4", "sensor_7"]
    corr = compute_correlation_summary(df, cols, high_corr_threshold=0.98)
    assert len(corr.high_corr_pairs) >= 1
    assert corr.high_corr_pairs.iloc[0]["feature_a"] == "sensor_2"
    assert corr.high_corr_pairs.iloc[0]["feature_b"] == "sensor_3"

    pca_res = fit_sensor_pca(df, cols, variance_target=0.95)
    assert pca_res.transformed.shape == (n, 4)
    assert np.isclose(pca_res.cumulative_variance_ratio[-1], 1.0)
    assert 1 <= pca_res.n_components_for_target <= 4
    assert pca_res.loadings.shape == (4, 4)
