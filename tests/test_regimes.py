"""Tests for K-Means vs DBSCAN regime clustering and per-regime normalization."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from turbofan_pdm.features.regimes import (
    RegimeNormalizer,
    compare_dbscan_regimes,
    fit_kmeans_regimes,
    verify_regime_normalization,
)


def _make_six_regime_df(n_per_regime: int = 80, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    centers = [
        (0.0, 0.0, 100.0),
        (10.0, 0.25, 100.0),
        (20.0, 0.70, 100.0),
        (25.0, 0.62, 60.0),
        (35.0, 0.84, 100.0),
        (42.0, 0.84, 100.0),
    ]
    rows: list[dict[str, float]] = []
    for idx, (op1, op2, op3) in enumerate(centers):
        for _ in range(n_per_regime):
            rows.append(
                {
                    "op_setting_1": op1 + rng.normal(0, 0.05),
                    "op_setting_2": op2 + rng.normal(0, 0.002),
                    "op_setting_3": op3 + rng.normal(0, 0.01),
                    "sensor_2": 500.0 + idx * 30.0 + rng.normal(0, 1.5),
                    "sensor_3": 1400.0 + idx * 50.0 + rng.normal(0, 3.0),
                }
            )
    return pd.DataFrame(rows)


def test_kmeans_and_dbscan_find_six_regimes() -> None:
    df = _make_six_regime_df()
    km = fit_kmeans_regimes(df, k_range=[2, 4, 6, 8], random_state=42)
    assert km.best_silhouette_k == 6
    assert km.chosen_k == 6
    assert len(km.sweep_table) == 4
    assert km.cluster_centers_original.shape == (6, 4)

    db = compare_dbscan_regimes(
        df,
        eps=0.35,
        min_samples=15,
        kmeans_labels=km.labels,
        random_state=42,
    )
    assert db.n_clusters == 6
    assert db.noise_fraction < 0.02
    assert db.ari_vs_kmeans is not None and db.ari_vs_kmeans > 0.98


def test_regime_normalizer_produces_zero_mean_unit_var() -> None:
    df = _make_six_regime_df()
    normalizer = RegimeNormalizer(n_regimes=6, random_state=42)

    with pytest.raises(RuntimeError):
        normalizer.predict_regimes(df)

    df_norm = normalizer.fit_transform(df, sensor_cols=["sensor_2", "sensor_3"])
    assert "regime" in df_norm.columns
    summary = verify_regime_normalization(df_norm, sensor_cols=["sensor_2", "sensor_3"])
    assert len(summary) == 6
    assert (summary["max_abs_mean"] < 1e-10).all()
    assert np.allclose(summary["mean_std"], 1.0, atol=1e-6)
