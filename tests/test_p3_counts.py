"""Tests for alarm-event counts and Poisson vs negative binomial comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from tests.p3_synth import make_fleet

from turbofan_pdm.counts import (
    alarm_event_counts,
    cameron_trivedi_test,
    compare_count_models,
    lr_overdispersion_test,
)
from turbofan_pdm.data.loader import SENSOR_COLS
from turbofan_pdm.features.pipeline import RULFeaturePipeline


def test_alarm_counts_shape_and_exposure() -> None:
    train = make_fleet(15, seed=2)
    pipe = RULFeaturePipeline(sensor_cols=SENSOR_COLS, n_regimes=1).fit(train)
    c = alarm_event_counts(train, pipe, baseline_cycles=20, sigma=3.0)
    assert len(c) == 15
    assert (c["events"] >= 0).all()
    assert np.allclose(c["life"].to_numpy(), train.groupby("unit_id")["cycle"].max().to_numpy())
    assert c["events"].sum() > 0  # drifting sensors must cross the limit


def test_alarm_counts_rejects_tiny_baseline() -> None:
    train = make_fleet(5, seed=2)
    pipe = RULFeaturePipeline(sensor_cols=SENSOR_COLS, n_regimes=1).fit(train)
    with pytest.raises(ValueError):
        alarm_event_counts(train, pipe, baseline_cycles=1)


def test_poisson_data_keeps_poisson() -> None:
    rng = np.random.default_rng(0)
    life = rng.uniform(100, 300, 400)
    y = rng.poisson(life * 0.03)
    res = compare_count_models(y, life)
    assert res.chosen == "poisson"
    assert 0.8 < res.pearson_dispersion < 1.25
    assert res.lr_p > 0.05


def test_negative_binomial_data_detected() -> None:
    rng = np.random.default_rng(1)
    life = rng.uniform(100, 300, 600)
    mu = life * 0.03
    alpha = 0.6
    y = rng.negative_binomial(1 / alpha, (1 / alpha) / (1 / alpha + mu))
    res = compare_count_models(y, life)
    assert res.chosen == "negative_binomial"
    assert res.lr_p < 1e-6 and res.cameron_trivedi_p < 0.01
    assert res.alpha_nb == pytest.approx(alpha, rel=0.35)
    assert res.aic_nb < res.aic_poisson


def test_design_matrix_supported() -> None:
    rng = np.random.default_rng(2)
    life = np.full(300, 200.0)
    g = rng.integers(0, 2, 300).astype(float)
    y = rng.poisson(200 * 0.02 * np.exp(0.7 * g))
    res = compare_count_models(y, life, pd.DataFrame({"g": g}))
    assert res.chosen == "poisson"
    assert len(res.pred_poisson) == 300


def test_lr_test_boundary_and_validation() -> None:
    stat, p = lr_overdispersion_test(-100.0, -100.5)  # NB worse -> no evidence
    assert stat == 0.0 and p == pytest.approx(0.5)
    t, p_ct = cameron_trivedi_test(np.array([0, 1, 2, 3, 4.0]), np.full(5, 2.0))
    assert np.isfinite(t) and 0 <= p_ct <= 1
    with pytest.raises(ValueError):
        compare_count_models(np.array([1, 2, 3]), np.array([1.0, 1.0, 1.0]))
    with pytest.raises(ValueError):
        compare_count_models(np.arange(10), np.zeros(10))
