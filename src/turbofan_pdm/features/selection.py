"""Sensor screening (flat-sensor removal), correlation analysis, and PCA."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from turbofan_pdm.data.loader import SENSOR_COLS


@dataclass(frozen=True)
class FlatSensorReport:
    """Summary of constant / near-constant sensor detection."""

    flat_sensors: list[str]
    informative_sensors: list[str]
    stats: pd.DataFrame


@dataclass(frozen=True)
class CorrelationSummary:
    """Pearson correlation matrix and highly collinear feature pairs."""

    corr_matrix: pd.DataFrame
    high_corr_pairs: pd.DataFrame


@dataclass(frozen=True)
class PCAResult:
    """Fitted PCA summary on standardized informative sensors."""

    feature_cols: list[str]
    explained_variance_ratio: np.ndarray
    cumulative_variance_ratio: np.ndarray
    n_components_for_target: int
    variance_target: float
    loadings: pd.DataFrame
    transformed: np.ndarray


def detect_flat_sensors(
    df: pd.DataFrame,
    sensor_cols: list[str] | None = None,
    std_threshold: float = 1e-6,
    unique_threshold: int = 1,
) -> FlatSensorReport:
    """Identify sensors with zero/near-zero variance or constant unique value."""
    cols = sensor_cols or [c for c in SENSOR_COLS if c in df.columns]
    if not cols:
        raise ValueError("No sensor columns found in dataframe.")

    records: list[dict[str, object]] = []
    flat: list[str] = []
    informative: list[str] = []

    for col in cols:
        series = df[col]
        std_val = float(series.std(ddof=0))
        nunique_val = int(series.nunique(dropna=True))
        is_flat = std_val <= std_threshold or nunique_val <= unique_threshold
        if is_flat:
            flat.append(col)
        else:
            informative.append(col)
        records.append(
            {
                "sensor": col,
                "mean": float(series.mean()),
                "std": std_val,
                "min": float(series.min()),
                "max": float(series.max()),
                "nunique": nunique_val,
                "is_flat": is_flat,
            }
        )

    stats_df = pd.DataFrame(records)
    return FlatSensorReport(
        flat_sensors=flat,
        informative_sensors=informative,
        stats=stats_df,
    )


def drop_flat_sensors(df: pd.DataFrame, flat_sensors: list[str]) -> pd.DataFrame:
    """Return a copy of the dataframe with identified flat sensors removed."""
    to_drop = [col for col in flat_sensors if col in df.columns]
    return df.drop(columns=to_drop).copy()


def compute_correlation_summary(
    df: pd.DataFrame,
    feature_cols: list[str],
    high_corr_threshold: float = 0.98,
) -> CorrelationSummary:
    """Compute Pearson correlation matrix and flag pairs exceeding |r| >= threshold."""
    if not feature_cols:
        raise ValueError("feature_cols cannot be empty.")

    corr_matrix = df[feature_cols].corr(method="pearson")
    pairs: list[dict[str, object]] = []
    cols = list(corr_matrix.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r_val = float(corr_matrix.iloc[i, j])
            if abs(r_val) >= high_corr_threshold:
                pairs.append(
                    {
                        "feature_a": cols[i],
                        "feature_b": cols[j],
                        "pearson_r": r_val,
                        "abs_r": abs(r_val),
                    }
                )

    pairs_df = (
        pd.DataFrame(pairs).sort_values("abs_r", ascending=False).reset_index(drop=True)
        if pairs
        else pd.DataFrame(columns=["feature_a", "feature_b", "pearson_r", "abs_r"])
    )
    return CorrelationSummary(corr_matrix=corr_matrix, high_corr_pairs=pairs_df)


def fit_sensor_pca(
    df: pd.DataFrame,
    feature_cols: list[str],
    variance_target: float = 0.95,
) -> PCAResult:
    """Standardize sensor features and fit full PCA to inspect dimensionality."""
    if not feature_cols:
        raise ValueError("feature_cols cannot be empty.")
    if not (0.0 < variance_target <= 1.0):
        raise ValueError(f"variance_target must be in (0, 1], got {variance_target}.")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[feature_cols].to_numpy(dtype="float64"))

    pca = PCA()
    transformed = pca.fit_transform(X_scaled)
    evr = pca.explained_variance_ratio_
    cum_evr = np.cumsum(evr)
    n_target = int(np.searchsorted(cum_evr, variance_target, side="left") + 1)
    n_target = min(n_target, len(feature_cols))

    pc_names = [f"PC{i + 1}" for i in range(len(evr))]
    loadings = pd.DataFrame(pca.components_.T, index=feature_cols, columns=pc_names)

    return PCAResult(
        feature_cols=list(feature_cols),
        explained_variance_ratio=evr,
        cumulative_variance_ratio=cum_evr,
        n_components_for_target=n_target,
        variance_target=variance_target,
        loadings=loadings,
        transformed=transformed,
    )
