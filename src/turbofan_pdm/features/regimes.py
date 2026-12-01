"""Operating-regime clustering (K-Means & DBSCAN) and per-regime normalization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from turbofan_pdm.data.loader import OP_SETTING_COLS


@dataclass(frozen=True)
class KMeansSweepRow:
    """Cluster quality metrics for a single k in K-Means sweep."""

    k: int
    inertia: float
    silhouette: float
    davies_bouldin: float


@dataclass(frozen=True)
class RegimeKMeansResult:
    """Result of K-Means operating-regime sweep and final assignment."""

    chosen_k: int
    best_silhouette_k: int
    sweep_table: pd.DataFrame
    labels: np.ndarray
    cluster_centers_scaled: np.ndarray
    cluster_centers_original: pd.DataFrame
    scaler: StandardScaler
    model: KMeans


@dataclass(frozen=True)
class DBSCANComparisonResult:
    """Result of DBSCAN density clustering on operating settings."""

    eps: float
    min_samples: int
    n_clusters: int
    noise_count: int
    noise_fraction: float
    silhouette_non_noise: float | None
    ari_vs_kmeans: float | None
    labels: np.ndarray


def _safe_silhouette(
    X: np.ndarray,
    labels: np.ndarray,
    sample_size: int = 10000,
    random_state: int = 42,
) -> float:
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or len(unique_labels) >= len(X):
        return float("nan")
    n_samples = min(sample_size, len(X))
    return float(
        silhouette_score(
            X,
            labels,
            sample_size=n_samples if n_samples < len(X) else None,
            random_state=random_state,
        )
    )


def fit_kmeans_regimes(
    df: pd.DataFrame,
    op_cols: list[str] | None = None,
    k_range: list[int] | None = None,
    chosen_k: int | None = None,
    random_state: int = 42,
) -> RegimeKMeansResult:
    """Sweep k for K-Means on standardized operating settings and fit chosen_k."""
    cols = op_cols or OP_SETTING_COLS
    ks = k_range or [2, 3, 4, 5, 6, 7, 8]

    scaler = StandardScaler()
    X_op = scaler.fit_transform(df[cols].to_numpy(dtype="float64"))

    sweep_rows: list[dict[str, float | int]] = []
    fitted_models: dict[int, tuple[KMeans, np.ndarray]] = {}

    for k in ks:
        model = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = model.fit_predict(X_op)
        sil = _safe_silhouette(X_op, labels, random_state=random_state)
        dbi = (
            float(davies_bouldin_score(X_op, labels))
            if len(np.unique(labels)) > 1
            else float("nan")
        )
        sweep_rows.append(
            {
                "k": int(k),
                "inertia": float(model.inertia_),
                "silhouette": sil,
                "davies_bouldin": dbi,
            }
        )
        fitted_models[int(k)] = (model, labels)

    sweep_df = pd.DataFrame(sweep_rows)
    best_sil_idx = int(sweep_df["silhouette"].idxmax())
    best_sil_k = int(sweep_df.loc[best_sil_idx, "k"])

    selected_k = chosen_k if chosen_k is not None else best_sil_k
    if selected_k not in fitted_models:
        model = KMeans(n_clusters=selected_k, n_init=10, random_state=random_state)
        labels = model.fit_predict(X_op)
    else:
        model, labels = fitted_models[selected_k]

    centers_orig = scaler.inverse_transform(model.cluster_centers_)
    centers_df = pd.DataFrame(centers_orig, columns=cols)
    centers_df.insert(0, "regime", np.arange(selected_k, dtype=int))

    return RegimeKMeansResult(
        chosen_k=selected_k,
        best_silhouette_k=best_sil_k,
        sweep_table=sweep_df,
        labels=labels,
        cluster_centers_scaled=model.cluster_centers_,
        cluster_centers_original=centers_df,
        scaler=scaler,
        model=model,
    )


def compare_dbscan_regimes(
    df: pd.DataFrame,
    op_cols: list[str] | None = None,
    eps: float = 0.35,
    min_samples: int = 25,
    kmeans_labels: np.ndarray | None = None,
    random_state: int = 42,
) -> DBSCANComparisonResult:
    """Run DBSCAN on standardized operating settings and compare against K-Means."""
    cols = op_cols or OP_SETTING_COLS
    scaler = StandardScaler()
    X_op = scaler.fit_transform(df[cols].to_numpy(dtype="float64"))

    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    labels = dbscan.fit_predict(X_op)

    non_noise_mask = labels != -1
    noise_count = int((~non_noise_mask).sum())
    noise_fraction = float(noise_count / len(labels)) if len(labels) else 0.0
    cluster_ids = sorted(set(labels[non_noise_mask].tolist()))
    n_clusters = len(cluster_ids)

    sil_non_noise: float | None = None
    if n_clusters >= 2 and non_noise_mask.sum() > n_clusters:
        sil_non_noise = _safe_silhouette(
            X_op[non_noise_mask],
            labels[non_noise_mask],
            random_state=random_state,
        )

    ari: float | None = None
    if kmeans_labels is not None and len(kmeans_labels) == len(labels):
        ari = float(adjusted_rand_score(kmeans_labels, labels))

    return DBSCANComparisonResult(
        eps=eps,
        min_samples=min_samples,
        n_clusters=n_clusters,
        noise_count=noise_count,
        noise_fraction=noise_fraction,
        silhouette_non_noise=sil_non_noise,
        ari_vs_kmeans=ari,
        labels=labels,
    )


class RegimeNormalizer:
    """Identify operating regimes from flight settings and normalize sensors per regime."""

    def __init__(
        self,
        op_cols: list[str] | None = None,
        sensor_cols: list[str] | None = None,
        n_regimes: int = 6,
        random_state: int = 42,
    ) -> None:
        self.op_cols = op_cols or list(OP_SETTING_COLS)
        self.sensor_cols = sensor_cols
        self.n_regimes = n_regimes
        self.random_state = random_state

        self.op_scaler_: StandardScaler | None = None
        self.kmeans_: KMeans | None = None
        self.regime_scalers_: dict[int, StandardScaler] = {}
        self.global_scaler_: StandardScaler | None = None

    def fit(self, df: pd.DataFrame, sensor_cols: list[str] | None = None) -> RegimeNormalizer:
        """Fit regime clusters on op_cols and per-regime StandardScalers on sensors."""
        if sensor_cols is not None:
            self.sensor_cols = list(sensor_cols)
        if not self.sensor_cols:
            raise ValueError("sensor_cols must be provided either at init or fit time.")

        self.op_scaler_ = StandardScaler()
        X_op = self.op_scaler_.fit_transform(df[self.op_cols].to_numpy(dtype="float64"))

        self.kmeans_ = KMeans(
            n_clusters=self.n_regimes,
            n_init=10,
            random_state=self.random_state,
        )
        regimes = self.kmeans_.fit_predict(X_op)

        sensor_values = df[self.sensor_cols].to_numpy(dtype="float64")
        self.global_scaler_ = StandardScaler().fit(sensor_values)
        self.regime_scalers_ = {}

        for regime_id in range(self.n_regimes):
            mask = regimes == regime_id
            if mask.any():
                self.regime_scalers_[regime_id] = StandardScaler().fit(sensor_values[mask])
            else:
                self.regime_scalers_[regime_id] = self.global_scaler_

        return self

    def predict_regimes(self, df: pd.DataFrame) -> np.ndarray:
        """Assign operating regime IDs using the fitted K-Means model."""
        if self.op_scaler_ is None or self.kmeans_ is None:
            raise RuntimeError("RegimeNormalizer must be fitted before calling predict_regimes.")
        X_op = self.op_scaler_.transform(df[self.op_cols].to_numpy(dtype="float64"))
        return self.kmeans_.predict(X_op)

    def transform(self, df: pd.DataFrame, regime_col: str = "regime") -> pd.DataFrame:
        """Return a copy of df with regime assignments and per-regime z-scored sensors."""
        if not self.sensor_cols or self.global_scaler_ is None:
            raise RuntimeError("RegimeNormalizer must be fitted before calling transform.")

        regimes = self.predict_regimes(df)
        out = df.copy()
        out[regime_col] = regimes.astype("int64")

        sensor_matrix = out[self.sensor_cols].to_numpy(dtype="float64").copy()
        for regime_id in np.unique(regimes):
            mask = regimes == regime_id
            scaler = self.regime_scalers_.get(int(regime_id), self.global_scaler_)
            sensor_matrix[mask] = scaler.transform(sensor_matrix[mask])

        out[self.sensor_cols] = sensor_matrix
        return out

    def fit_transform(
        self,
        df: pd.DataFrame,
        sensor_cols: list[str] | None = None,
        regime_col: str = "regime",
    ) -> pd.DataFrame:
        """Fit on df and return normalized dataframe."""
        return self.fit(df, sensor_cols=sensor_cols).transform(df, regime_col=regime_col)


def verify_regime_normalization(
    df_norm: pd.DataFrame,
    sensor_cols: list[str],
    regime_col: str = "regime",
) -> pd.DataFrame:
    """Compute per-regime mean and std after normalization to confirm zero-mean/unit-var."""
    records: list[dict[str, float | int]] = []
    for regime_id, group in df_norm.groupby(regime_col):
        means = group[sensor_cols].mean().abs()
        stds = group[sensor_cols].std(ddof=0)
        records.append(
            {
                "regime": int(regime_id),
                "n_rows": int(len(group)),
                "max_abs_mean": float(means.max()),
                "mean_std": float(stds.mean()),
            }
        )
    return pd.DataFrame(records).sort_values("regime").reset_index(drop=True)
