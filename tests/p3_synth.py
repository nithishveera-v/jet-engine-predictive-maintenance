"""Synthetic C-MAPSS-like fleets shared by the Phase P3 tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from turbofan_pdm.data.loader import ALL_COLS, add_piecewise_rul

FLAT = {1, 5, 10, 16, 18, 19}


def make_fleet(
    n_units: int = 30, seed: int = 0, min_life: int = 60, max_life: int = 110
) -> pd.DataFrame:
    """Run-to-failure trajectories whose sensors drift upward towards failure."""
    rng = np.random.default_rng(seed)
    rows: list[list[float]] = []
    for uid in range(1, n_units + 1):
        life = int(rng.integers(min_life, max_life))
        for cyc in range(1, life + 1):
            frac = cyc / life
            sensors = [
                518.67 if i in FLAT else 500.0 + 8.0 * (i % 4 + 1) * frac**2 + rng.normal(0, 0.3)
                for i in range(1, 22)
            ]
            rows.append([uid, cyc, 0.0, 0.0, 100.0, *sensors])
    df = pd.DataFrame(rows, columns=ALL_COLS)
    df["unit_id"] = df["unit_id"].astype("int64")
    df["cycle"] = df["cycle"].astype("int64")
    return add_piecewise_rul(df, rul_cap=125)


def truncate_fleet(df: pd.DataFrame, keep_frac: float = 0.6) -> tuple[pd.DataFrame, pd.Series]:
    """Cut each engine at keep_frac of its life, returning the test frame and true end RUL."""
    parts, ruls = [], []
    for _, grp in df.groupby("unit_id"):
        k = max(int(len(grp) * keep_frac), 20)
        parts.append(grp.iloc[:k][ALL_COLS])
        ruls.append(len(grp) - k)
    return pd.concat(parts, ignore_index=True), pd.Series(ruls, name="rul", dtype="int64")
