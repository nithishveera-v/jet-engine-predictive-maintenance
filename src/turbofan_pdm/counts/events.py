"""Derive per-engine alarm-event counts from sensor trajectories.

C-MAPSS contains no logged fault events, so a count variable has to be constructed. We define
an *alarm event* as a rising edge of a health-index exceedance:

1. Sensors are regime-normalised (per-regime z-scores fitted on the training engines).
2. Each informative sensor is oriented so that "up" means "more degraded", using the sign of
   its mean shift between each engine's first ``baseline_cycles`` and its last
   ``baseline_cycles`` cycles.
3. The health index ``h_t`` is the mean of the oriented sensors.
4. The healthy reference is the first ``baseline_cycles`` of every engine; the alarm limit is
   ``mean(h_ref) + sigma * std(h_ref)``.
5. An alarm event is a cycle where ``h_t`` exceeds the limit while ``h_{t-1}`` did not.

The count is therefore the number of separate excursions above the limit during an engine's
life. It is a derived monitoring statistic, not a field-recorded fault count.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from turbofan_pdm.features.pipeline import RULFeaturePipeline


def _orientation(norm: pd.DataFrame, sensors: list[str], n: int) -> pd.Series:
    """+1 if a sensor rises towards end of life, -1 if it falls (fleet-wide)."""
    ordered = norm.sort_values(["unit_id", "cycle"])
    first = ordered.groupby("unit_id").head(n)[sensors].mean()
    last = ordered.groupby("unit_id").tail(n)[sensors].mean()
    sign = np.sign(last - first)
    return sign.replace(0.0, 1.0)


def alarm_event_counts(
    train_df: pd.DataFrame,
    pipeline: RULFeaturePipeline,
    baseline_cycles: int = 30,
    sigma: float = 3.0,
) -> pd.DataFrame:
    """Per-engine alarm counts for one subset.

    Returns a DataFrame with ``unit_id``, ``life`` (cycles observed = exposure), ``events``
    and ``limit`` (the alarm limit on the health index, identical for all rows).
    ``pipeline`` must already be fitted on ``train_df``.
    """
    if baseline_cycles < 2:
        raise ValueError("baseline_cycles must be >= 2.")
    sensors = list(pipeline.informative_sensors_)
    norm = pipeline.transform_normalized(train_df).sort_values(["unit_id", "cycle"])
    sign = _orientation(norm, sensors, baseline_cycles)
    norm = norm.assign(health=(norm[sensors] * sign).mean(axis=1))

    ref = norm.groupby("unit_id").head(baseline_cycles)["health"]
    limit = float(ref.mean() + sigma * ref.std(ddof=0))

    rows: list[dict[str, float]] = []
    for uid, grp in norm.groupby("unit_id", sort=True):
        above = (grp["health"].to_numpy() > limit).astype(int)
        edges = np.diff(np.concatenate([[0], above])) == 1
        rows.append(
            {
                "unit_id": int(uid),
                "life": float(len(grp)),
                "events": float(edges.sum()),
                "limit": limit,
            }
        )
    out = pd.DataFrame(rows)
    out["events"] = out["events"].astype("int64")
    return out
