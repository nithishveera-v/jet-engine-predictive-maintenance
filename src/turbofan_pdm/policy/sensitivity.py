"""Sensitivity of policy savings to the (assumed) cost parameters."""

from __future__ import annotations

import numpy as np
import pandas as pd

from turbofan_pdm.config import CostsConfig
from turbofan_pdm.policy.simulate import (
    alarm_cycle_matrix,
    fixed_interval_alarms,
    policy_cost_matrix,
    tune_threshold_leave_fold_out,
)


def cost_sensitivity(
    engine_scores: list[np.ndarray],
    life: np.ndarray,
    fold_of_engine: np.ndarray,
    base_costs: CostsConfig,
    failure_ratios: list[float],
    lost_life_values: list[float],
    fixed_interval_grid: list[int],
    consecutive: int,
    n_thresholds: int,
) -> pd.DataFrame:
    """Re-tune and re-simulate every policy over a grid of cost assumptions.

    ``failure_ratios`` multiply the planned-maintenance cost to give the unplanned-failure cost
    (planned cost is held at its configured value). For each cell the fixed interval and the
    model threshold are re-tuned (model threshold leave-fold-out). Returns one row per cell with
    mean euro cost per engine of each policy and the model-driven saving versus run-to-failure
    and versus the best fixed interval.
    """
    life = np.asarray(life, dtype="float64")
    n = len(life)
    thresholds = np.unique(
        np.quantile(np.concatenate(engine_scores), np.linspace(0.02, 0.999, n_thresholds))
    )
    alarms = alarm_cycle_matrix(engine_scores, thresholds, consecutive)
    fi = fixed_interval_alarms(n, fixed_interval_grid)

    rows = []
    for ratio in failure_ratios:
        for lost in lost_life_values:
            c = CostsConfig(
                planned_maintenance_eur=base_costs.planned_maintenance_eur,
                unplanned_failure_eur=base_costs.planned_maintenance_eur * ratio,
                lost_life_eur_per_cycle=lost,
            )
            chosen = tune_threshold_leave_fold_out(alarms, life, fold_of_engine, thresholds, c)
            model_cost = float(policy_cost_matrix(alarms, life, c)[np.arange(n), chosen].mean())
            fixed_cost = float(policy_cost_matrix(fi, life, c).mean(axis=0).min())
            rtf = c.unplanned_failure_eur
            rows.append(
                {
                    "failure_ratio": ratio,
                    "lost_life_eur_per_cycle": lost,
                    "run_to_failure": rtf,
                    "fixed_interval_best": fixed_cost,
                    "model_driven": model_cost,
                    "model_saving_vs_rtf": rtf - model_cost,
                    "model_saving_vs_fixed": fixed_cost - model_cost,
                    "model_beats_fixed": model_cost < fixed_cost,
                    "model_beats_rtf": model_cost < rtf,
                }
            )
    return pd.DataFrame(rows)
