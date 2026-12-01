"""Translate the euro assumptions in configs/ into per-prediction classifier costs."""

from __future__ import annotations

from turbofan_pdm.config import CostsConfig


def classifier_costs(costs: CostsConfig, horizon_cycles: int) -> tuple[float, float]:
    """Return ``(cost_false_negative, cost_false_positive)`` in euros per cycle-level decision.

    - False negative (a cycle inside the failure window is not flagged): the engine is not
      pulled and risks an unplanned failure instead of a planned visit, so the avoidable loss is
      ``unplanned_failure - planned_maintenance``.
    - False positive (a cycle outside the window is flagged): maintenance happens too early. We
      charge a planned visit plus the useful life forfeited, taking half the horizon as the
      expected lost life of a flag raised somewhere beyond the window edge:
      ``planned + lost_life_per_cycle * horizon / 2``.

    This is a per-decision proxy used for threshold choice. The policy simulation
    (``turbofan_pdm.policy``) prices whole engine lifecycles instead.
    """
    if horizon_cycles < 1:
        raise ValueError("horizon_cycles must be >= 1.")
    fn = costs.unplanned_failure_eur - costs.planned_maintenance_eur
    fp = costs.planned_maintenance_eur + costs.lost_life_eur_per_cycle * horizon_cycles / 2.0
    if fn <= 0 or fp <= 0:
        raise ValueError("Costs imply non-positive error costs; check configs/default.yaml.")
    return float(fn), float(fp)
