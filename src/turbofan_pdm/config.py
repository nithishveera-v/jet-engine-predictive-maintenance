"""Configuration loader for turbofan-pdm."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DataConfig:
    """Dataset download and loading configuration."""

    url: str
    outer_zip_sha256: str
    inner_zip_member: str
    inner_zip_sha256: str
    raw_dir: Path
    processed_dir: Path
    subsets: list[str]
    rul_cap: int


@dataclass(frozen=True)
class FeaturesConfig:
    """Feature selection and PCA configuration."""

    flat_std_threshold: float
    flat_unique_threshold: int
    high_corr_threshold: float
    pca_variance_target: float


@dataclass(frozen=True)
class RegimesConfig:
    """Operating-regime clustering and per-regime normalization configuration."""

    op_setting_cols: list[str]
    multi_regime_subsets: list[str]
    kmeans_k_range: list[int]
    expected_regimes_multi: int
    dbscan_eps: float
    dbscan_min_samples: int


@dataclass(frozen=True)
class TrackingConfig:
    """Experiment tracking configuration."""

    mlflow_tracking_uri: str
    experiment_name: str


@dataclass(frozen=True)
class ReportsConfig:
    """Report and notebook output paths."""

    output_dir: Path
    figures_dir: Path
    eda_report_path: Path
    eda_notebook_path: Path
    results_p2_path: Path


@dataclass(frozen=True)
class P2ModelsConfig:
    """Phase P2 RUL modeling and CV configuration."""

    cv_folds: int
    rolling_windows: list[int]
    sequence_length: int
    models_dir: Path
    mlflow_experiment_name: str
    lasso_alphas: list[float]
    ridge_alphas: list[float]
    rf_n_estimators: int
    rf_max_depths: list[int]
    rf_min_samples_leaf: list[int]
    hgbr_max_iters: list[int]
    hgbr_max_depths: list[int]
    hgbr_learning_rates: list[float]
    rnn_hidden_sizes: list[int]
    rnn_num_layers: int
    rnn_dropout: float
    rnn_lr_grid: list[float]
    rnn_batch_size: int
    rnn_max_epochs: int
    rnn_patience: int
    rnn_device: str


@dataclass(frozen=True)
class ProjectConfig:
    """Top-level typed configuration."""

    name: str
    random_seed: int
    data: DataConfig
    features: FeaturesConfig
    regimes: RegimesConfig
    tracking: TrackingConfig
    reports: ReportsConfig
    p2_models: P2ModelsConfig


def _resolve_path(raw_path: str, base_dir: Path | None) -> Path:
    path = Path(raw_path)
    if base_dir is not None and not path.is_absolute():
        return base_dir / path
    return path


def load_config(
    config_path: str | Path = "configs/default.yaml",
    base_dir: str | Path | None = None,
) -> ProjectConfig:
    """Load and validate project configuration from YAML."""
    cfg_file = Path(config_path)
    if not cfg_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_file}")

    with cfg_file.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle)

    root = Path(base_dir) if base_dir is not None else None
    project = raw["project"]
    data = raw["data"]
    features = raw["features"]
    regimes = raw["regimes"]
    tracking = raw["tracking"]
    reports = raw["reports"]
    p2 = raw["p2_models"]

    return ProjectConfig(
        name=str(project["name"]),
        random_seed=int(project["random_seed"]),
        data=DataConfig(
            url=str(data["url"]),
            outer_zip_sha256=str(data["outer_zip_sha256"]),
            inner_zip_member=str(data["inner_zip_member"]),
            inner_zip_sha256=str(data["inner_zip_sha256"]),
            raw_dir=_resolve_path(str(data["raw_dir"]), root),
            processed_dir=_resolve_path(str(data["processed_dir"]), root),
            subsets=[str(s) for s in data["subsets"]],
            rul_cap=int(data["rul_cap"]),
        ),
        features=FeaturesConfig(
            flat_std_threshold=float(features["flat_std_threshold"]),
            flat_unique_threshold=int(features["flat_unique_threshold"]),
            high_corr_threshold=float(features["high_corr_threshold"]),
            pca_variance_target=float(features["pca_variance_target"]),
        ),
        regimes=RegimesConfig(
            op_setting_cols=[str(c) for c in regimes["op_setting_cols"]],
            multi_regime_subsets=[str(s) for s in regimes["multi_regime_subsets"]],
            kmeans_k_range=[int(k) for k in regimes["kmeans_k_range"]],
            expected_regimes_multi=int(regimes["expected_regimes_multi"]),
            dbscan_eps=float(regimes["dbscan_eps"]),
            dbscan_min_samples=int(regimes["dbscan_min_samples"]),
        ),
        tracking=TrackingConfig(
            mlflow_tracking_uri=str(tracking["mlflow_tracking_uri"]),
            experiment_name=str(tracking["experiment_name"]),
        ),
        reports=ReportsConfig(
            output_dir=_resolve_path(str(reports["output_dir"]), root),
            figures_dir=_resolve_path(str(reports["figures_dir"]), root),
            eda_report_path=_resolve_path(str(reports["eda_report_path"]), root),
            eda_notebook_path=_resolve_path(str(reports["eda_notebook_path"]), root),
            results_p2_path=_resolve_path(str(reports["results_p2_path"]), root),
        ),
        p2_models=P2ModelsConfig(
            cv_folds=int(p2["cv_folds"]),
            rolling_windows=[int(w) for w in p2["rolling_windows"]],
            sequence_length=int(p2["sequence_length"]),
            models_dir=_resolve_path(str(p2["models_dir"]), root),
            mlflow_experiment_name=str(p2["mlflow_experiment_name"]),
            lasso_alphas=[float(a) for a in p2["lasso_alphas"]],
            ridge_alphas=[float(a) for a in p2["ridge_alphas"]],
            rf_n_estimators=int(p2["rf_n_estimators"]),
            rf_max_depths=[int(d) for d in p2["rf_max_depths"]],
            rf_min_samples_leaf=[int(m) for m in p2["rf_min_samples_leaf"]],
            hgbr_max_iters=[int(i) for i in p2["hgbr_max_iters"]],
            hgbr_max_depths=[int(d) for d in p2["hgbr_max_depths"]],
            hgbr_learning_rates=[float(lr) for lr in p2["hgbr_learning_rates"]],
            rnn_hidden_sizes=[int(h) for h in p2["rnn_hidden_sizes"]],
            rnn_num_layers=int(p2["rnn_num_layers"]),
            rnn_dropout=float(p2["rnn_dropout"]),
            rnn_lr_grid=[float(lr) for lr in p2["rnn_lr_grid"]],
            rnn_batch_size=int(p2["rnn_batch_size"]),
            rnn_max_epochs=int(p2["rnn_max_epochs"]),
            rnn_patience=int(p2["rnn_patience"]),
            rnn_device=str(p2["rnn_device"]),
        ),
    )
