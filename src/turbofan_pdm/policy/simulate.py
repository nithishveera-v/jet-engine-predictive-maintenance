"""Cost simulation of maintenance policies on run-to-failure engine histories.

Every engine has a known failure cycle ``T`` (its last training cycle). A policy decides a
removal cycle ``t`` for each engine; the euro cost of one engine is

- ``t < T``  (planned removal):  ``planned_maintenance + lost_life_per_cycle * (T - t)``
- ``t >= T`` (no removal in time): ``unplanned_failure``

Policies:

- **run-to-failure**: never remove, so ``t = inf``.
- **fixed-interval**: remove at age ``I`` (the same ``I`` for the whole fleet).
- **model-driven**: remove at the first cycle where the classifier score stays above a
  threshold for ``alarm_consecutive`` cycles in a row.
- **oracle** (reference lower bound, not achievable): remove one cycle before failure.

Tuned parameters (fixed interval ``I``, model threshold) are chosen to minimise mean cost. For
the model-driven policy the threshold for each GroupKFold fold is chosen on the *other* folds'
engines only, so no engine's threshold is tuned on that engine itself. The fixed interval is a
single fleet-wide number tuned in-sample; its small optimism is stated in the report.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from turbofan_pdm.config import CostsConfig


def first_sustained_alarm(scores: np.ndarray, threshold: float, consecutive: int) -> float:
    """1-based cycle at which ``consecutive`` successive scores >= threshold are first complete.

    Returns ``inf`` if no such run exists.
    """
    above = (np.asarray(scores) >= threshold).astype("int64")
    if consecutive <= 1:
        hit = np.flatnonzero(above)
        return float(hit[0] + 1) if hit.size else float("inf")
    if above.size < consecutive:
        return float("inf")
    window = np.convolve(above, np.ones(consecutive, dtype="int64"), mode="valid")
    hit = np.flatnonzero(window == consecutive)
    return float(hit[0] + consecutive) if hit.size else float("inf")


def alarm_cycle_matrix(
    engine_scores: list[np.ndarray],
    thresholds: np.ndarray,
    consecutive: int,
) -> np.ndarray:
    """(n_engines, n_thresholds) matrix of removal cycles (inf = never)."""
    out = np.full((len(engine_scores), len(thresholds)), np.inf)
    for i, sc in enumerate(engine_scores):
        for j, thr in enumerate(thresholds):
            out[i, j] = first_sustained_alarm(sc, float(thr), consecutive)
    return out


def fixed_interval_alarms(n_engines: int, intervals: list[int]) -> np.ndarray:
    """(n_engines, n_intervals) removal cycles for age-based replacement."""
    return np.tile(np.asarray(intervals, dtype="float64"), (n_engines, 1))


def policy_cost_matrix(
    removal_cycle: np.ndarray,
    failure_cycle: np.ndarray,
    costs: CostsConfig,
) -> np.ndarray:
    """Euro cost per engine and candidate parameter; shape follows ``removal_cycle``."""
    t = np.asarray(removal_cycle, dtype="float64")
    big_t = np.asarray(failure_cycle, dtype="float64")[:, None]
    planned = t < big_t
    early = costs.planned_maintenance_eur + costs.lost_life_eur_per_cycle * (big_t - t)
    return np.where(planned, early, costs.unplanned_failure_eur)


@dataclass
class PolicyOutcome:
    """Result of simulating all policies on one engine set."""

    n_engines: int
    mean_cost_eur: dict[str, float]
    failure_rate: dict[str, float]
    mean_lost_life_cycles: dict[str, float]
    fixed_interval_best: int
    fixed_interval_conservative: int
    model_thresholds_per_fold: list[float]
    per_engine_cost: dict[str, np.ndarray]

    def table(self) -> pd.DataFrame:
        base = self.mean_cost_eur["run_to_failure"]
        rows = []
        for name, cost in self.mean_cost_eur.items():
            rows.append(
                {
                    "policy": name,
                    "mean_cost_eur_per_engine": cost,
                    "saving_vs_run_to_failure_eur": base - cost,
                    "saving_vs_run_to_failure_pct": 100.0 * (base - cost) / base,
                    "unplanned_failure_rate": self.failure_rate[name],
                    "mean_lost_life_cycles": self.mean_lost_life_cycles[name],
                }
            )
        return pd.DataFrame(rows)


def _summ(
    removal: np.ndarray, life: np.ndarray, costs: CostsConfig
) -> tuple[float, float, float, np.ndarray]:
    cost = policy_cost_matrix(removal[:, None], life, costs)[:, 0]
    failed = ~(removal < life)
    lost = np.where(failed, 0.0, life - removal)
    return float(cost.mean()), float(failed.mean()), float(lost.mean()), cost


def tune_threshold_leave_fold_out(
    alarm_matrix: np.ndarray,
    life: np.ndarray,
    fold_of_engine: np.ndarray,
    thresholds: np.ndarray,
    costs: CostsConfig,
) -> np.ndarray:
    """Per-engine threshold chosen on engines outside that engine's fold. Returns column index."""
    cost = policy_cost_matrix(alarm_matrix, life, costs)
    chosen = np.zeros(len(life), dtype=int)
    for k in np.unique(fold_of_engine):
        other = fold_of_engine != k
        chosen[fold_of_engine == k] = int(np.argmin(cost[other].mean(axis=0)))
    return chosen


def simulate_policies(
    engine_scores: list[np.ndarray],
    life: np.ndarray,
    fold_of_engine: np.ndarray,
    costs: CostsConfig,
    fixed_interval_grid: list[int],
    consecutive: int,
    n_thresholds: int,
    classifier_threshold: float | None = None,
) -> PolicyOutcome:
    """Simulate run-to-failure, fixed-interval, model-driven (and oracle) policies.

    ``engine_scores[i]`` are the out-of-fold classifier scores for engine ``i`` over its cycles
    1..life[i]. ``fold_of_engine[i]`` is the GroupKFold fold in which engine ``i`` was scored.
    If ``classifier_threshold`` is given, a second model policy using that fixed threshold
    (the cost-based classifier threshold) is reported as ``model_driven_classifier_threshold``.
    """
    life = np.asarray(life, dtype="float64")
    n = len(life)
    all_scores = np.concatenate(engine_scores)
    thresholds = np.unique(np.quantile(all_scores, np.linspace(0.02, 0.999, n_thresholds)))
    alarms = alarm_cycle_matrix(engine_scores, thresholds, consecutive)
    chosen = tune_threshold_leave_fold_out(alarms, life, fold_of_engine, thresholds, costs)
    model_removal = alarms[np.arange(n), chosen]
    fold_thr = [
        float(thresholds[chosen[fold_of_engine == k][0]]) for k in np.unique(fold_of_engine)
    ]

    fi_alarms = fixed_interval_alarms(n, fixed_interval_grid)
    fi_cost = policy_cost_matrix(fi_alarms, life, costs).mean(axis=0)
    best_i = int(fixed_interval_grid[int(np.argmin(fi_cost))])
    conservative_i = int(np.floor(np.quantile(life, 0.10)))

    removals: dict[str, np.ndarray] = {
        "run_to_failure": np.full(n, np.inf),
        f"fixed_interval_best_I{best_i}": np.full(n, float(best_i)),
        f"fixed_interval_conservative_I{conservative_i}": np.full(n, float(conservative_i)),
        "model_driven": model_removal,
    }
    if classifier_threshold is not None:
        removals["model_driven_classifier_threshold"] = np.array(
            [first_sustained_alarm(s, classifier_threshold, consecutive) for s in engine_scores]
        )
    removals["oracle_lower_bound"] = life - 1.0

    mean_cost, fail, lost, per_engine = {}, {}, {}, {}
    for name, rem in removals.items():
        mean_cost[name], fail[name], lost[name], per_engine[name] = _summ(rem, life, costs)
    return PolicyOutcome(
        n_engines=n,
        mean_cost_eur=mean_cost,
        failure_rate=fail,
        mean_lost_life_cycles=lost,
        fixed_interval_best=best_i,
        fixed_interval_conservative=conservative_i,
        model_thresholds_per_fold=fold_thr,
        per_engine_cost=per_engine,
    )
