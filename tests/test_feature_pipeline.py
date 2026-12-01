"""Tests for RULFeaturePipeline causality, regime handling, and zero test leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd

from turbofan_pdm.data.loader import ALL_COLS, OP_SETTING_COLS, SENSOR_COLS, add_piecewise_rul
from turbofan_pdm.features.pipeline import RULFeaturePipeline


def _make_multi_regime_data(n_units: int = 4, n_cycles: int = 40, seed: int = 9) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    centers = [(0.0, 0.0, 100.0), (20.0, 0.7, 100.0), (42.0, 0.84, 100.0)]
    rows: list[list[float]] = []
    for uid in range(1, n_units + 1):
        for cyc in range(1, n_cycles + 1):
            c_idx = (uid + cyc) % len(centers)
            op = [
                centers[c_idx][0] + rng.normal(0, 0.01),
                centers[c_idx][1] + rng.normal(0, 0.001),
                centers[c_idx][2],
            ]
            sensors = []
            for s_idx in range(1, 22):
                if s_idx in (1, 5, 18, 19):
                    # Flat within each regime, shifts across regimes
                    sensors.append(100.0 + c_idx * 50.0)
                else:
                    sensors.append(500.0 + c_idx * 30.0 + cyc * 0.2 + rng.normal(0, 0.1))
            rows.append([uid, cyc, *op, *sensors])
    df = pd.DataFrame(rows, columns=ALL_COLS)
    df["unit_id"] = df["unit_id"].astype("int64")
    df["cycle"] = df["cycle"].astype("int64")
    return add_piecewise_rul(df, rul_cap=125)


def test_no_future_or_cross_engine_leakage() -> None:
    train_df = _make_multi_regime_data(n_units=4, n_cycles=40, seed=1)
    test_df = _make_multi_regime_data(n_units=2, n_cycles=25, seed=2).drop(
        columns=["rul", "rul_raw"]
    )

    pipe = RULFeaturePipeline(
        op_cols=OP_SETTING_COLS,
        sensor_cols=SENSOR_COLS,
        n_regimes=3,
        rolling_windows=(5, 15),
    ).fit(train_df)

    # Multi-regime within-regime flat sensors are detected and removed
    assert set(pipe.flat_sensors_) == {"sensor_1", "sensor_5", "sensor_18", "sensor_19"}

    # 1) Transforming corrupted test data must not mutate train features or fitted scalers
    X_train_before, _ = pipe.transform_tabular(train_df)
    X_test_orig, _ = pipe.transform_tabular(test_df)

    test_extreme = test_df.copy()
    test_extreme.loc[test_extreme["cycle"] > 10, "sensor_2"] = 1e6
    test_extreme.loc[test_extreme["unit_id"] == 2, "sensor_3"] = -1e6

    X_test_corrupted, _ = pipe.transform_tabular(test_extreme)
    X_train_after, _ = pipe.transform_tabular(train_df)
    assert np.array_equal(X_train_before, X_train_after)

    # 2) Future cycles (> 10) on unit 1 and all cycles on unit 2 cannot affect unit 1 cycles <= 10
    mask_u1_early = ((test_df["unit_id"] == 1) & (test_df["cycle"] <= 10)).to_numpy()
    assert np.allclose(X_test_orig[mask_u1_early], X_test_corrupted[mask_u1_early], atol=1e-6)

    # 3) Sequence builder causality & cross-engine isolation
    X_seq_orig, _, meta_orig = pipe.build_sequences(test_df, sequence_length=12)
    X_seq_corr, _, _ = pipe.build_sequences(test_extreme, sequence_length=12)
    seq_mask = ((meta_orig["unit_id"] == 1) & (meta_orig["cycle"] <= 10)).to_numpy()
    assert np.allclose(X_seq_orig[seq_mask], X_seq_corr[seq_mask], atol=1e-6)


def test_sequence_padding_for_short_test_units() -> None:
    train_df = _make_multi_regime_data(n_units=3, n_cycles=35, seed=3)
    short_test = _make_multi_regime_data(n_units=2, n_cycles=8, seed=4).drop(
        columns=["rul", "rul_raw"]
    )
    pipe = RULFeaturePipeline(n_regimes=3).fit(train_df)
    X_last, y_last, meta = pipe.build_sequences(
        short_test, sequence_length=30, last_cycle_only=True
    )
    assert y_last is None
    assert X_last.shape == (2, 30, len(pipe.sequence_feature_cols_))
    assert list(meta["unit_id"]) == [1, 2]
    assert list(meta["cycle"]) == [8, 8]
