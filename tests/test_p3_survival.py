"""Tests for Kaplan-Meier, Cox, PH check and failure-probability curves."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from tests.p3_synth import make_fleet, truncate_fleet

from turbofan_pdm.data.loader import SENSOR_COLS
from turbofan_pdm.features.pipeline import RULFeaturePipeline
from turbofan_pdm.survival import (
    build_engine_table,
    check_proportional_hazards,
    conditional_failure_probability,
    failure_probability_curve,
    fit_cox,
    fit_kaplan_meier,
    logrank_two_groups,
    risk_profile_curves,
)


def test_km_matches_empirical_without_censoring() -> None:
    d = np.array([1, 2, 3, 4, 5], dtype=float)
    km = fit_kaplan_meier(d, np.ones(5))
    s = km.survival_function_at_times([0, 1, 3, 5]).to_numpy()
    assert np.allclose(s, [1.0, 0.8, 0.4, 0.0])


def test_km_handles_censoring() -> None:
    km = fit_kaplan_meier(np.array([2.0, 3.0, 4.0, 5.0]), np.array([1, 0, 1, 0]))
    # at t=2: 1 failure of 4 at risk -> 0.75; at t=4: 1 of 2 at risk -> 0.375
    s = km.survival_function_at_times([2, 3, 4]).to_numpy()
    assert np.allclose(s, [0.75, 0.75, 0.375])


def test_km_rejects_empty() -> None:
    with pytest.raises(ValueError):
        fit_kaplan_meier(np.array([]), np.array([]))


def test_logrank_detects_difference() -> None:
    rng = np.random.default_rng(0)
    a = rng.weibull(5, 150) * 100
    b = rng.weibull(5, 150) * 160
    same = logrank_two_groups(a, np.ones(150), rng.weibull(5, 150) * 100, np.ones(150))
    diff = logrank_two_groups(a, np.ones(150), b, np.ones(150))
    assert diff["p_value"] < 1e-6 < 0.01 < same["p_value"]


def test_failure_curve_monotone_and_bounded() -> None:
    km = fit_kaplan_meier(np.arange(10, 60, dtype=float), np.ones(50))
    f = failure_probability_curve(km, 80)
    assert f.iloc[0] == 0.0 and f.iloc[-1] == pytest.approx(1.0)
    assert (np.diff(f.to_numpy()) >= -1e-12).all()


def test_conditional_failure_probability() -> None:
    surv = pd.Series(1.0 - np.linspace(0, 1, 101), index=np.arange(101))
    assert conditional_failure_probability(surv, 50, 25) == pytest.approx(0.5)
    assert np.isnan(conditional_failure_probability(surv, 100, 10))


def _cox_table(n: int = 300, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    life = rng.exponential(np.exp(-0.9 * x1)) * 100 + 5  # larger x1 -> shorter life
    return pd.DataFrame({"x1": x1, "x2": x2, "duration": life, "event": 1})


def test_cox_recovers_effect_direction_and_ph_check() -> None:
    tab = _cox_table()
    res = fit_cox(tab, ["x1", "x2"], penalizer=0.01)
    coef = res.model.params_
    assert coef["x1"] > 0.3 and abs(coef["x2"]) < 0.3
    assert res.train_concordance > 0.6
    assert res.concordance(tab, "duration", "event") == pytest.approx(
        res.train_concordance, abs=0.02
    )
    ph = check_proportional_hazards(res, tab, alpha=0.05)
    assert set(ph.columns) >= {"covariate", "test_statistic", "p_value", "violated"}
    assert len(ph) == 2
    assert not ph["violated_bonferroni"].any()  # exponential data satisfy PH


def test_cox_rejects_empty_features() -> None:
    with pytest.raises(ValueError):
        fit_cox(_cox_table(), [])


def test_risk_profiles_ordered_by_risk() -> None:
    tab = _cox_table()
    res = fit_cox(tab, ["x1", "x2"], penalizer=0.01)
    prof = risk_profile_curves(res, tab, [0.1, 0.5, 0.9], max_cycle=150)
    assert list(prof.columns) == ["q10", "q50", "q90"]
    assert prof["q90"].iloc[50] >= prof["q10"].iloc[50]
    assert (prof.to_numpy() >= 0).all() and (prof.to_numpy() <= 1).all()


def test_build_engine_table_marks_censoring_and_true_life() -> None:
    train = make_fleet(12, seed=3)
    full = make_fleet(8, seed=4)
    test, rul = truncate_fleet(full, 0.6)
    pipe = RULFeaturePipeline(sensor_cols=SENSOR_COLS, n_regimes=1).fit(train)
    tab = build_engine_table(train, test, rul, pipe, early_cycles=10)
    assert (tab.loc[tab.source == "train", "event"] == 1).all()
    assert (tab.loc[tab.source == "test", "event"] == 0).all()
    te = tab[tab.source == "test"].reset_index(drop=True)
    expected_life = full.groupby("unit_id")["cycle"].max().to_numpy()
    assert np.allclose(te["true_life"].to_numpy(), expected_life)
    assert (te["duration"] < te["true_life"]).all()
    assert any(c.startswith("early_") for c in tab.columns)
    with pytest.raises(ValueError):
        build_engine_table(train, test, rul.iloc[:-1], pipe, early_cycles=10)
