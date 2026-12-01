"""Tests for C-MAPSS data loading and piecewise-linear RUL calculation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from turbofan_pdm.data.loader import (
    ALL_COLS,
    OP_SETTING_COLS,
    SENSOR_COLS,
    add_piecewise_rul,
    attach_test_rul,
    get_test_last_cycles,
    load_subset,
)


def _make_synthetic_table(unit_lengths: dict[int, int], seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[list[float]] = []
    for unit_id, length in unit_lengths.items():
        for cycle in range(1, length + 1):
            op = rng.normal(0.0, 0.01, size=len(OP_SETTING_COLS)).tolist()
            sensors = (100.0 + cycle * 0.05 + rng.normal(0.0, 0.1, size=len(SENSOR_COLS))).tolist()
            rows.append([unit_id, cycle, *op, *sensors])
    df = pd.DataFrame(rows, columns=ALL_COLS)
    df["unit_id"] = df["unit_id"].astype("int64")
    df["cycle"] = df["cycle"].astype("int64")
    return df


def test_add_piecewise_rul_caps_at_125() -> None:
    df = _make_synthetic_table({1: 200, 2: 50})
    labeled = add_piecewise_rul(df, rul_cap=125)

    u1 = labeled[labeled["unit_id"] == 1].sort_values("cycle")
    assert u1["rul_raw"].iloc[0] == 199
    assert u1["rul"].iloc[0] == 125
    assert u1.loc[u1["cycle"] == 75, "rul"].item() == 125
    assert u1.loc[u1["cycle"] == 76, "rul"].item() == 124
    assert u1["rul"].iloc[-1] == 0

    u2 = labeled[labeled["unit_id"] == 2].sort_values("cycle")
    assert u2["rul"].iloc[0] == 49
    assert u2["rul"].iloc[-1] == 0


def test_attach_test_rul_and_last_cycles() -> None:
    test_df = _make_synthetic_table({1: 40, 2: 80})
    rul_series = pd.Series([150, 20], name="rul")

    labeled = attach_test_rul(test_df, rul_series, rul_cap=125)
    u1_last = labeled[(labeled["unit_id"] == 1) & (labeled["cycle"] == 40)]["rul"].item()
    assert u1_last == 125  # 150 capped at 125

    last_cycles = get_test_last_cycles(test_df, rul_series, rul_cap=125)
    assert list(last_cycles["unit_id"]) == [1, 2]
    assert list(last_cycles["rul"]) == [125, 20]
    assert list(last_cycles["rul_raw"]) == [150, 20]


def test_load_subset_from_disk(tmp_path: Path) -> None:
    train_df = _make_synthetic_table({1: 30, 2: 40})
    test_df = _make_synthetic_table({1: 20, 2: 25})
    rul_series = pd.Series([15, 30])

    train_df.to_csv(tmp_path / "train_FD001.txt", sep=" ", header=False, index=False)
    test_df.to_csv(tmp_path / "test_FD001.txt", sep=" ", header=False, index=False)
    rul_series.to_csv(tmp_path / "RUL_FD001.txt", header=False, index=False)

    loaded_train, loaded_test, loaded_rul = load_subset(tmp_path, "FD001", rul_cap=125)
    assert len(loaded_train) == 70
    assert "rul" in loaded_train.columns
    assert len(loaded_test) == 45
    assert loaded_rul.tolist() == [15, 30]


def test_load_subset_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown C-MAPSS subset"):
        load_subset(tmp_path, "FD999")

    with pytest.raises(FileNotFoundError):
        load_subset(tmp_path, "FD001")
