"""Tests for Pandera schema and domain data-quality checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from turbofan_pdm.data.loader import ALL_COLS, OP_SETTING_COLS, SENSOR_COLS, add_piecewise_rul
from turbofan_pdm.data.validation import (
    DataValidationError,
    validate_cmapss_dataframe,
    validate_subset_bundle,
)


def _valid_train_df() -> pd.DataFrame:
    rng = np.random.default_rng(123)
    rows: list[list[float]] = []
    for unit_id in (1, 2):
        for cycle in range(1, 26):
            op = rng.normal(0.0, 0.01, size=len(OP_SETTING_COLS)).tolist()
            sensors = rng.normal(50.0, 1.0, size=len(SENSOR_COLS)).tolist()
            rows.append([unit_id, cycle, *op, *sensors])
    df = pd.DataFrame(rows, columns=ALL_COLS)
    df["unit_id"] = df["unit_id"].astype("int64")
    df["cycle"] = df["cycle"].astype("int64")
    return add_piecewise_rul(df, rul_cap=125)


def test_validate_subset_bundle_passes() -> None:
    train_df = _valid_train_df()
    test_df = train_df.drop(columns=["rul", "rul_raw"]).copy()
    rul_series = pd.Series([10, 25], name="rul")

    reports = validate_subset_bundle(train_df, test_df, rul_series, rul_cap=125)
    assert reports["train"].passed is True
    assert reports["train"].n_units == 2
    assert reports["test"].passed is True


def test_validate_rejects_nan() -> None:
    df = _valid_train_df()
    df.loc[3, "sensor_2"] = np.nan
    with pytest.raises(DataValidationError):
        validate_cmapss_dataframe(df, require_rul=True)


def test_validate_rejects_inf() -> None:
    df = _valid_train_df()
    df.loc[4, "sensor_7"] = np.inf
    with pytest.raises(DataValidationError, match="Infinite values"):
        validate_cmapss_dataframe(df, require_rul=True)


def test_validate_rejects_duplicate_unit_cycle() -> None:
    df = _valid_train_df()
    df.loc[1, "cycle"] = 1
    with pytest.raises(DataValidationError, match="Duplicate"):
        validate_cmapss_dataframe(df, require_rul=True)


def test_validate_rejects_cycle_gap() -> None:
    df = _valid_train_df()
    df = df[~((df["unit_id"] == 1) & (df["cycle"] == 5))].reset_index(drop=True)
    with pytest.raises(DataValidationError, match="non-consecutive"):
        validate_cmapss_dataframe(df, require_rul=True)


def test_validate_rejects_non_unit_start_cycle() -> None:
    df = _valid_train_df()
    df = df[~((df["unit_id"] == 2) & (df["cycle"] == 1))].reset_index(drop=True)
    with pytest.raises(DataValidationError, match="starts at cycle 2"):
        validate_cmapss_dataframe(df, require_rul=True)


def test_validate_rejects_mismatched_rul_length() -> None:
    train_df = _valid_train_df()
    test_df = train_df.drop(columns=["rul", "rul_raw"]).copy()
    with pytest.raises(DataValidationError, match="RUL vector length"):
        validate_subset_bundle(train_df, test_df, pd.Series([10]))
