"""Kaplan-Meier estimation and log-rank comparison (lifelines)."""

from __future__ import annotations

import numpy as np
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test


def fit_kaplan_meier(
    durations: np.ndarray,
    events: np.ndarray,
    label: str = "KM",
) -> KaplanMeierFitter:
    """Fit a Kaplan-Meier survival curve; ``events`` is 1 for failure, 0 for censored."""
    durations = np.asarray(durations, dtype="float64")
    events = np.asarray(events, dtype="int64")
    if durations.shape != events.shape or durations.size == 0:
        raise ValueError("durations and events must be non-empty and the same length.")
    return KaplanMeierFitter().fit(durations, event_observed=events, label=label)


def logrank_two_groups(
    durations_a: np.ndarray,
    events_a: np.ndarray,
    durations_b: np.ndarray,
    events_b: np.ndarray,
) -> dict[str, float]:
    """Two-sample log-rank test (null: identical survival curves)."""
    res = logrank_test(
        durations_a, durations_b, event_observed_A=events_a, event_observed_B=events_b
    )
    return {"test_statistic": float(res.test_statistic), "p_value": float(res.p_value)}
