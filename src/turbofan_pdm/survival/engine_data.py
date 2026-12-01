"""Engine-level survival table: one row per engine with duration, event flag and covariates."""

from __future__ import annotations

import numpy as np
import pandas as pd

from turbofan_pdm.features.pipeline import RULFeaturePipeline


def early_life_features(
    df: pd.DataFrame,
    pipeline: RULFeaturePipeline,
    early_cycles: int,
) -> pd.DataFrame:
    """Mean of regime-normalised informative sensors over each engine's first ``early_cycles``.

    Only the first cycles are used, so the covariates are known long before failure and carry
    no information about the engine's last cycles (no look-ahead into the failure event).
    """
    if early_cycles < 1:
        raise ValueError(f"early_cycles must be >= 1, got {early_cycles}.")
    norm = pipeline.transform_normalized(df)
    early = norm[norm["cycle"] <= early_cycles]
    feats = early.groupby("unit_id")[pipeline.informative_sensors_].mean()
    feats.columns = [f"early_{c}" for c in feats.columns]
    return feats


def build_engine_table(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_rul: pd.Series,
    pipeline: RULFeaturePipeline,
    early_cycles: int,
) -> pd.DataFrame:
    """Build the per-engine survival table for one subset.

    Columns: ``unit_id``, ``source`` (train/test), ``duration`` (last observed cycle),
    ``event`` (1 = failure observed, 0 = right-censored), ``true_life`` (failure cycle; known
    for test engines only through the NASA RUL file, so it is used for evaluation, never fitting),
    plus ``early_*`` covariates.

    Train engines run to failure (event=1). Test engines stop before failure (event=0).
    """
    unit_ids = sorted(test_df["unit_id"].unique().tolist())
    if len(unit_ids) != len(test_rul):
        raise ValueError(f"Test units ({len(unit_ids)}) and RUL entries ({len(test_rul)}) differ.")

    tr_last = train_df.groupby("unit_id")["cycle"].max()
    te_last = test_df.groupby("unit_id")["cycle"].max()
    te_rul = pd.Series(test_rul.to_numpy(dtype="int64"), index=unit_ids)

    train_tab = pd.DataFrame(
        {
            "unit_id": tr_last.index,
            "source": "train",
            "duration": tr_last.to_numpy(dtype="float64"),
            "event": 1,
            "true_life": tr_last.to_numpy(dtype="float64"),
        }
    )
    test_tab = pd.DataFrame(
        {
            "unit_id": te_last.index,
            "source": "test",
            "duration": te_last.to_numpy(dtype="float64"),
            "event": 0,
            "true_life": (te_last + te_rul.loc[te_last.index]).to_numpy(dtype="float64"),
        }
    )
    train_feats = early_life_features(train_df, pipeline, early_cycles)
    test_feats = early_life_features(test_df, pipeline, early_cycles)
    train_tab = train_tab.join(train_feats, on="unit_id")
    test_tab = test_tab.join(test_feats, on="unit_id")
    table = pd.concat([train_tab, test_tab], ignore_index=True)
    if not np.isfinite(table.filter(like="early_").to_numpy()).all():
        raise ValueError("Non-finite early-life covariates; an engine has no early cycles.")
    return table
