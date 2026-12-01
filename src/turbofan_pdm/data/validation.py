"""Data-quality and schema validation for NASA C-MAPSS dataframes."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import pandera as pa

from turbofan_pdm.data.loader import INDEX_COLS, OP_SETTING_COLS, SENSOR_COLS


class DataValidationError(ValueError):
    """Raised when C-MAPSS data fails schema or domain integrity checks."""


@dataclass(frozen=True)
class ValidationReport:
    """Summary of validation checks passed for a dataset."""

    n_rows: int
    n_units: int
    max_cycle: int
    min_cycle: int
    null_count: int
    has_rul: bool
    passed: bool


def _build_schema(require_rul: bool, rul_cap: int) -> pa.DataFrameSchema:
    columns: dict[str, pa.Column] = {
        "unit_id": pa.Column(
            int,
            checks=pa.Check.ge(1),
            nullable=False,
            coerce=False,
        ),
        "cycle": pa.Column(
            int,
            checks=pa.Check.ge(1),
            nullable=False,
            coerce=False,
        ),
    }

    for col in OP_SETTING_COLS + SENSOR_COLS:
        columns[col] = pa.Column(
            float,
            checks=pa.Check(lambda s: s.notna().all(), error=f"NaN detected in {col}"),
            nullable=False,
            coerce=False,
        )

    if require_rul:
        columns["rul_raw"] = pa.Column(int, checks=pa.Check.ge(0), nullable=False, coerce=False)
        columns["rul"] = pa.Column(
            int,
            checks=[pa.Check.ge(0), pa.Check.le(rul_cap)],
            nullable=False,
            coerce=False,
        )

    return pa.DataFrameSchema(columns, strict=False, ordered=False)


def _check_cycle_continuity(df: pd.DataFrame) -> None:
    """Ensure every engine unit starts at cycle 1 with consecutive step +1 and no duplicates."""
    if df.duplicated(subset=INDEX_COLS).any():
        dups = df[df.duplicated(subset=INDEX_COLS)][INDEX_COLS].head(5).to_dict("records")
        raise DataValidationError(f"Duplicate (unit_id, cycle) rows found: {dups}")

    for unit_id, group in df.groupby("unit_id", sort=False):
        cycles = group["cycle"].to_numpy()
        if cycles[0] != 1:
            raise DataValidationError(f"Unit {unit_id} starts at cycle {cycles[0]} instead of 1.")
        if len(cycles) > 1 and not ((cycles[1:] - cycles[:-1]) == 1).all():
            raise DataValidationError(f"Unit {unit_id} has non-consecutive or decreasing cycles.")


def validate_cmapss_dataframe(
    df: pd.DataFrame,
    require_rul: bool = True,
    rul_cap: int = 125,
) -> ValidationReport:
    """Validate schema, missing values, finite numbers, cycle continuity, and RUL bounds."""
    if df.empty:
        raise DataValidationError("DataFrame is empty.")

    schema = _build_schema(require_rul=require_rul, rul_cap=rul_cap)
    try:
        schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as exc:
        raise DataValidationError(f"Schema validation failed:\n{exc.failure_cases}") from exc

    numeric_cols = OP_SETTING_COLS + SENSOR_COLS
    if not df[numeric_cols].map(pd.notna).all().all():
        raise DataValidationError("Missing values found in numeric columns.")

    # Reject +/-inf values explicitly
    inf_mask = df[numeric_cols].isin([float("inf"), float("-inf")]).any()
    if inf_mask.any():
        bad_cols = inf_mask[inf_mask].index.tolist()
        raise DataValidationError(f"Infinite values found in columns: {bad_cols}")

    _check_cycle_continuity(df)

    if require_rul:
        # Within each unit, RUL must be non-increasing as cycle increases
        for unit_id, group in df.groupby("unit_id", sort=False):
            ruls = group["rul_raw"].to_numpy()
            if len(ruls) > 1 and (ruls[1:] >= ruls[:-1]).any():
                raise DataValidationError(f"Unit {unit_id} has non-decreasing rul_raw.")

    return ValidationReport(
        n_rows=int(len(df)),
        n_units=int(df["unit_id"].nunique()),
        max_cycle=int(df["cycle"].max()),
        min_cycle=int(df["cycle"].min()),
        null_count=int(df.isna().sum().sum()),
        has_rul=require_rul,
        passed=True,
    )


def validate_subset_bundle(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    rul_series: pd.Series,
    rul_cap: int = 125,
) -> dict[str, ValidationReport]:
    """Validate train, test, and RUL ground-truth alignment for one C-MAPSS subset."""
    train_report = validate_cmapss_dataframe(train_df, require_rul=True, rul_cap=rul_cap)
    test_report = validate_cmapss_dataframe(test_df, require_rul=False, rul_cap=rul_cap)

    n_test_units = test_df["unit_id"].nunique()
    if len(rul_series) != n_test_units:
        raise DataValidationError(
            f"RUL vector length ({len(rul_series)}) != test unit count ({n_test_units})."
        )
    if rul_series.isna().any() or (rul_series < 0).any():
        raise DataValidationError("Test RUL vector contains missing or negative values.")

    return {"train": train_report, "test": test_report}
