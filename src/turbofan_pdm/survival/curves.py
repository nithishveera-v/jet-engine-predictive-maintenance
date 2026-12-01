"""Failure-probability-over-time curves from Kaplan-Meier and Cox survival functions."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

from turbofan_pdm.survival.cox import CoxResult


def failure_probability_curve(
    kmf: KaplanMeierFitter,
    max_cycle: int,
) -> pd.Series:
    """F(t) = 1 - S(t) on an integer cycle grid 0..max_cycle (non-decreasing, in [0, 1])."""
    grid = np.arange(0, max_cycle + 1)
    surv = kmf.survival_function_at_times(grid).to_numpy(dtype="float64")
    return pd.Series(1.0 - surv, index=grid, name="failure_probability")


def conditional_failure_probability(survival: pd.Series, age: int, horizon: int) -> float:
    """P(fail in (age, age + horizon] | alive at age) = 1 - S(age + horizon) / S(age).

    ``survival`` is S(t) indexed by cycle. Returns NaN if S(age) is 0 (nothing left at risk).
    """
    s_now = float(survival.asof(age))
    s_later = float(survival.asof(age + horizon))
    if s_now <= 0.0:
        return float("nan")
    return float(np.clip(1.0 - s_later / s_now, 0.0, 1.0))


def risk_profile_curves(
    result: CoxResult,
    table: pd.DataFrame,
    quantiles: list[float],
    max_cycle: int,
) -> pd.DataFrame:
    """Cox survival curves for engines sitting at given quantiles of the partial hazard.

    Returns a DataFrame indexed by cycle with one failure-probability column per quantile
    ("q10", "q50", ...), each the curve of the real engine closest to that quantile.
    """
    risk = result.partial_hazard(table)
    grid = np.arange(0, max_cycle + 1)
    cols: dict[str, np.ndarray] = {}
    for q in quantiles:
        target = float(np.quantile(risk.to_numpy(), q))
        idx = (risk - target).abs().idxmin()
        surv = result.model.predict_survival_function(
            result.standardise(table.loc[[idx]]), times=grid
        )
        cols[f"q{int(round(q * 100))}"] = 1.0 - surv.iloc[:, 0].to_numpy(dtype="float64")
    return pd.DataFrame(cols, index=grid)
