"""Tests for maintenance policy simulation and cost sensitivity."""

from __future__ import annotations

import numpy as np
import pytest

from turbofan_pdm.config import CostsConfig
from turbofan_pdm.policy import (
    alarm_cycle_matrix,
    cost_sensitivity,
    fixed_interval_alarms,
    policy_cost_matrix,
    simulate_policies,
)
from turbofan_pdm.policy.simulate import first_sustained_alarm

COSTS = CostsConfig(
    planned_maintenance_eur=100.0, unplanned_failure_eur=1000.0, lost_life_eur_per_cycle=2.0
)


def test_first_sustained_alarm() -> None:
    s = np.array([0.1, 0.9, 0.2, 0.9, 0.9, 0.9])
    assert first_sustained_alarm(s, 0.5, 1) == 2.0
    assert first_sustained_alarm(s, 0.5, 2) == 5.0
    assert first_sustained_alarm(s, 0.5, 3) == 6.0
    assert first_sustained_alarm(s, 0.95, 1) == np.inf
    assert first_sustained_alarm(np.array([0.9]), 0.5, 2) == np.inf


def test_cost_matrix_values() -> None:
    life = np.array([100.0, 100.0, 100.0])
    removal = np.array([[np.inf], [60.0], [100.0]])
    c = policy_cost_matrix(removal, life, COSTS)[:, 0]
    assert c.tolist() == [1000.0, 100.0 + 2.0 * 40.0, 1000.0]  # removal at T is a failure


def test_alarm_matrix_and_fixed_interval_shapes() -> None:
    scores = [np.linspace(0, 1, 50), np.linspace(0, 1, 80)]
    m = alarm_cycle_matrix(scores, np.array([0.2, 0.9]), 2)
    assert m.shape == (2, 2) and (m[:, 0] < m[:, 1]).all()
    assert fixed_interval_alarms(3, [10, 20]).shape == (3, 2)


def _fleet(n: int = 60, seed: int = 0) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    life = rng.integers(100, 200, n).astype(float)
    scores = []
    for L in life:
        t = np.arange(1, int(L) + 1)
        scores.append(
            np.clip((t - (L - 40)) / 40, 0, 1) * 0.9
            + rng.normal(0, 0.03, len(t)).clip(-0.05, 0.05)
            + 0.05
        )
    return scores, life, np.arange(n) % 5


def test_simulation_orders_policies_sensibly() -> None:
    scores, life, folds = _fleet()
    out = simulate_policies(scores, life, folds, COSTS, [60, 80, 100], 2, 40)
    m = out.mean_cost_eur
    assert m["run_to_failure"] == 1000.0
    assert m["oracle_lower_bound"] == pytest.approx(100.0 + 2.0)
    assert m["model_driven"] < m["run_to_failure"]
    assert m["oracle_lower_bound"] <= m["model_driven"]
    best = next(v for k, v in m.items() if k.startswith("fixed_interval_best"))
    assert m["model_driven"] < best  # informative scores beat a blind interval
    assert out.fixed_interval_best in (60, 80, 100)
    tab = out.table()
    assert tab.loc[tab.policy == "run_to_failure", "saving_vs_run_to_failure_eur"].iloc[0] == 0.0


def test_uninformative_scores_cannot_beat_fixed_interval_by_much() -> None:
    rng = np.random.default_rng(3)
    life = rng.integers(100, 200, 60).astype(float)
    scores = [rng.random(int(L)) for L in life]
    out = simulate_policies(scores, life, np.arange(60) % 5, COSTS, [60, 80, 100], 2, 30)
    best_fixed = next(
        v for k, v in out.mean_cost_eur.items() if k.startswith("fixed_interval_best")
    )
    assert out.mean_cost_eur["model_driven"] >= best_fixed * 0.9


def test_sensitivity_grid_and_rtf_scaling() -> None:
    scores, life, folds = _fleet()
    df = cost_sensitivity(scores, life, folds, COSTS, [2.0, 10.0], [0.0, 2.0], [60, 80, 100], 2, 30)
    assert len(df) == 4
    assert df.loc[df.failure_ratio == 10.0, "run_to_failure"].eq(1000.0).all()
    cell = df[(df.failure_ratio == 10.0) & (df.lost_life_eur_per_cycle == 2.0)].iloc[0]
    assert cell["model_driven"] == pytest.approx(
        simulate_policies(scores, life, folds, COSTS, [60, 80, 100], 2, 30).mean_cost_eur[
            "model_driven"
        ]
    )
    # a more expensive failure cannot make the model-driven saving vs RTF smaller
    low = df[(df.failure_ratio == 2.0) & (df.lost_life_eur_per_cycle == 2.0)][
        "model_saving_vs_rtf"
    ].iloc[0]
    assert cell["model_saving_vs_rtf"] > low
