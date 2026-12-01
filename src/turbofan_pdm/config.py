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
class CostsConfig:
    """Illustrative maintenance cost assumptions (euros). Not measured data."""

    planned_maintenance_eur: float
    unplanned_failure_eur: float
    lost_life_eur_per_cycle: float


@dataclass(frozen=True)
class SurvivalConfig:
    """Kaplan-Meier / Cox settings."""

    early_life_cycles: int
    cox_penalizer: float
    ph_alpha: float
    curve_max_cycle: int
    risk_profile_quantiles: list[float]
    conditional_horizon: int


@dataclass(frozen=True)
class ClassifierConfig:
    """'Fails within N cycles' classifier settings."""

    horizon_cycles: int
    cv_folds: int
    logreg_c: float
    logreg_max_iter: int
    svm_c: float
    svm_gamma: str
    svm_max_train_rows: int
    rf_n_estimators: int
    rf_max_depth: int
    rf_min_samples_leaf: int
    threshold_candidates: int


@dataclass(frozen=True)
class CountsConfig:
    """Fleet alarm-count model settings."""

    baseline_cycles: int
    alarm_sigma: float
    overdispersion_alpha: float


@dataclass(frozen=True)
class PolicyConfig:
    """Maintenance policy simulation settings."""

    fixed_interval_grid: list[int]
    alarm_consecutive: int
    threshold_candidates: int
    primary_model: str
    sensitivity_failure_ratios: list[float]
    sensitivity_lost_life_eur_per_cycle: list[float]


@dataclass(frozen=True)
class P3Config:
    """Phase P3 configuration."""

    results_p3_path: Path
    costs: CostsConfig
    survival: SurvivalConfig
    classifier: ClassifierConfig
    counts: CountsConfig
    policy: PolicyConfig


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
    p3: P3Config | None = None


def _resolve_path(raw_path: str, base_dir: Path | None) -> Path:
    path = Path(raw_path)
    if base_dir is not None and not path.is_absolute():
        return base_dir / path
    return path


def _load_p3(raw: dict[str, Any], root: Path | None) -> P3Config:
    return P3Config(
        results_p3_path=_resolve_path(str(raw["results_p3_path"]), root),
        costs=CostsConfig(**{k: float(v) for k, v in raw["costs"].items()}),
        survival=SurvivalConfig(
            early_life_cycles=int(raw["survival"]["early_life_cycles"]),
            cox_penalizer=float(raw["survival"]["cox_penalizer"]),
            ph_alpha=float(raw["survival"]["ph_alpha"]),
            curve_max_cycle=int(raw["survival"]["curve_max_cycle"]),
            risk_profile_quantiles=[float(q) for q in raw["survival"]["risk_profile_quantiles"]],
            conditional_horizon=int(raw["survival"]["conditional_horizon"]),
        ),
        classifier=ClassifierConfig(
            horizon_cycles=int(raw["classifier"]["horizon_cycles"]),
            cv_folds=int(raw["classifier"]["cv_folds"]),
            logreg_c=float(raw["classifier"]["logreg_c"]),
            logreg_max_iter=int(raw["classifier"]["logreg_max_iter"]),
            svm_c=float(raw["classifier"]["svm_c"]),
            svm_gamma=str(raw["classifier"]["svm_gamma"]),
            svm_max_train_rows=int(raw["classifier"]["svm_max_train_rows"]),
            rf_n_estimators=int(raw["classifier"]["rf_n_estimators"]),
            rf_max_depth=int(raw["classifier"]["rf_max_depth"]),
            rf_min_samples_leaf=int(raw["classifier"]["rf_min_samples_leaf"]),
            threshold_candidates=int(raw["classifier"]["threshold_candidates"]),
        ),
        counts=CountsConfig(
            baseline_cycles=int(raw["counts"]["baseline_cycles"]),
            alarm_sigma=float(raw["counts"]["alarm_sigma"]),
            overdispersion_alpha=float(raw["counts"]["overdispersion_alpha"]),
        ),
        policy=PolicyConfig(
            fixed_interval_grid=[int(i) for i in raw["policy"]["fixed_interval_grid"]],
            alarm_consecutive=int(raw["policy"]["alarm_consecutive"]),
            threshold_candidates=int(raw["policy"]["threshold_candidates"]),
            primary_model=str(raw["policy"]["primary_model"]),
            sensitivity_failure_ratios=[
                float(r) for r in raw["policy"]["sensitivity_failure_ratios"]
            ],
            sensitivity_lost_life_eur_per_cycle=[
                float(r) for r in raw["policy"]["sensitivity_lost_life_eur_per_cycle"]
            ],
        ),
    )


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

    p3_cfg = _load_p3(raw["p3"], root) if "p3" in raw else None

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
        p3=p3_cfg,
    )
