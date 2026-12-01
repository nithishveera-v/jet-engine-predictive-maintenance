"""Tests for the 'fails within 30 cycles' classifier, cost threshold and metrics."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from tests.p3_synth import make_fleet, truncate_fleet

from turbofan_pdm.classification import (
    CLASSIFIER_NAMES,
    binary_metrics,
    build_classifier,
    classifier_costs,
    cost_optimal_threshold,
    label_failure_within,
    prepare_folds,
    run_classifiers,
)
from turbofan_pdm.config import load_config
from turbofan_pdm.data.loader import attach_test_rul


def test_label_uses_inclusive_horizon() -> None:
    y = label_failure_within(np.array([0, 29, 30, 31, 100]), 30)
    assert y.tolist() == [1, 1, 1, 0, 0]


def test_classifier_costs_from_config() -> None:
    cfg = load_config("configs/default.yaml").p3
    fn, fp = classifier_costs(cfg.costs, 30)
    assert fn == cfg.costs.unplanned_failure_eur - cfg.costs.planned_maintenance_eur
    assert fp == cfg.costs.planned_maintenance_eur + cfg.costs.lost_life_eur_per_cycle * 15
    with pytest.raises(ValueError):
        classifier_costs(cfg.costs, 0)


def test_cost_threshold_matches_brute_force() -> None:
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.2).astype(int)
    s = np.clip(y * 0.4 + rng.random(400) * 0.7, 0, 1)
    thr, curve = cost_optimal_threshold(y, s, cost_fn=10.0, cost_fp=1.0, max_candidates=1000)
    brute = [
        (10.0 * np.sum((s < t) & (y == 1)) + 1.0 * np.sum((s >= t) & (y == 0)), t)
        for t in np.unique(s)
    ]
    assert curve["cost"].min() == pytest.approx(
        min(c for c, _ in brute) if min(c for c, _ in brute) <= 10.0 * y.sum() else 10.0 * y.sum()
    )
    pred = s >= thr
    cost = 10.0 * np.sum(~pred & (y == 1)) + np.sum(pred & (y == 0))
    assert cost == pytest.approx(curve["cost"].min())


def test_cost_ratio_moves_threshold_the_right_way() -> None:
    rng = np.random.default_rng(1)
    y = (rng.random(600) < 0.2).astype(int)
    s = np.clip(y * 0.35 + rng.random(600) * 0.8, 0, 1)
    cheap_miss, _ = cost_optimal_threshold(y, s, 1.0, 5.0)
    dear_miss, _ = cost_optimal_threshold(y, s, 50.0, 1.0)
    assert dear_miss <= cheap_miss  # expensive misses -> flag more -> lower threshold


def test_never_alarm_option_is_available() -> None:
    y = np.zeros(50, dtype=int)
    thr, curve = cost_optimal_threshold(y, np.linspace(0, 1, 50), 100.0, 1.0)
    assert curve["cost"].min() == 0.0 and thr > 1.0


def test_binary_metrics_known_values() -> None:
    y = np.array([1, 1, 0, 0, 0, 1])
    s = np.array([0.9, 0.4, 0.8, 0.1, 0.2, 0.7])
    m = binary_metrics(y, s, 0.5, cost_fn=10.0, cost_fp=1.0)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 2)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert m["cost_per_row_eur"] == pytest.approx(11.0 / 6)
    assert 0 <= m["pr_auc"] <= 1


def test_build_classifier_names() -> None:
    cfg = load_config("configs/default.yaml").p3.classifier
    for name in CLASSIFIER_NAMES:
        assert hasattr(build_classifier(name, cfg, 0), "fit")
    with pytest.raises(ValueError):
        build_classifier("nope", cfg, 0)


def test_run_classifiers_end_to_end_synthetic() -> None:
    base = load_config("configs/default.yaml")
    p3 = dataclasses.replace(
        base.p3,
        classifier=dataclasses.replace(
            base.p3.classifier, cv_folds=3, rf_n_estimators=30, svm_max_train_rows=800
        ),
    )
    cfg = dataclasses.replace(base, p3=p3)
    train = make_fleet(18, seed=5)
    full = make_fleet(9, seed=6)
    test, rul = truncate_fleet(full, 0.8)
    test_lab = attach_test_rul(test, rul, 125)

    folds = prepare_folds(train, cfg, n_regimes=1)
    assert len(folds) == 3
    train_units = train["unit_id"].to_numpy()
    for fd in folds:  # GroupKFold: no engine on both sides
        assert not set(train_units[fd.train_idx]) & set(train_units[fd.val_idx])
    fn, fp = classifier_costs(cfg.p3.costs, 30)
    runs = run_classifiers(train, test_lab, folds, cfg, 1, fn, fp)
    assert set(runs) == set(CLASSIFIER_NAMES)
    y_train = label_failure_within(train["rul_raw"], 30)
    for run in runs.values():
        assert not np.isnan(run.oof_scores).any()
        assert run.cv_metrics["pr_auc"] > y_train.mean() + 0.2  # clearly beats prevalence
        assert 0.0 <= run.test_metrics["recall"] <= 1.0
        assert run.test_last_metrics["n"] == 9
