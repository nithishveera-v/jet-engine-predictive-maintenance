"""GroupKFold cross-validation, hyperparameter selection, and artifact persistence."""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from turbofan_pdm.config import ProjectConfig
from turbofan_pdm.data.loader import SENSOR_COLS
from turbofan_pdm.features.pipeline import RULFeaturePipeline
from turbofan_pdm.models.metrics import evaluate_predictions
from turbofan_pdm.models.rnn import PyTorchGRUTrainer

MODEL_NAMES: tuple[str, ...] = (
    "naive_mean",
    "lasso",
    "ridge",
    "random_forest",
    "hist_gbr",
    "gru_rnn",
)


@dataclass(frozen=True)
class ModelTrainingResult:
    """Summary of GroupKFold CV selection for one model on one subset."""

    subset: str
    model_name: str
    best_params: dict[str, Any]
    cv_rmse: float
    cv_mae: float
    cv_nasa_score: float
    artifact_path: Path


@dataclass(frozen=True)
class SubsetTrainingSummary:
    """All trained models and selected best model for one C-MAPSS subset."""

    subset: str
    n_regimes: int
    pipeline_path: Path
    best_model_name: str
    results: list[ModelTrainingResult]


def _build_sklearn_estimator(model_name: str, params: dict[str, Any], seed: int) -> Any:
    if model_name == "naive_mean":
        return DummyRegressor(strategy="mean")
    if model_name == "lasso":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    Lasso(
                        alpha=float(params["alpha"]),
                        max_iter=5000,
                        random_state=seed,
                    ),
                ),
            ]
        )
    if model_name == "ridge":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=float(params["alpha"]), random_state=seed)),
            ]
        )
    if model_name == "random_forest":
        return RandomForestRegressor(
            n_estimators=int(params["n_estimators"]),
            max_depth=int(params["max_depth"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            max_features="sqrt",
            n_jobs=-1,
            random_state=seed,
        )
    if model_name == "hist_gbr":
        return HistGradientBoostingRegressor(
            max_iter=int(params["max_iter"]),
            max_depth=int(params["max_depth"]),
            learning_rate=float(params["learning_rate"]),
            random_state=seed,
        )
    raise ValueError(f"Unsupported tabular model_name: {model_name}")


def _tabular_param_grid(model_name: str, cfg: ProjectConfig) -> list[dict[str, Any]]:
    p2 = cfg.p2_models
    if model_name == "naive_mean":
        return [{}]
    if model_name == "lasso":
        return [{"alpha": a} for a in p2.lasso_alphas]
    if model_name == "ridge":
        return [{"alpha": a} for a in p2.ridge_alphas]
    if model_name == "random_forest":
        return [
            {
                "n_estimators": p2.rf_n_estimators,
                "max_depth": depth,
                "min_samples_leaf": leaf,
            }
            for depth, leaf in itertools.product(p2.rf_max_depths, p2.rf_min_samples_leaf)
        ]
    if model_name == "hist_gbr":
        return [
            {
                "max_iter": iters,
                "max_depth": depth,
                "learning_rate": lr,
            }
            for iters, depth, lr in itertools.product(
                p2.hgbr_max_iters, p2.hgbr_max_depths, p2.hgbr_learning_rates
            )
        ]
    raise ValueError(f"Unknown tabular model: {model_name}")


def _prepare_cv_folds(
    train_df: pd.DataFrame,
    n_regimes: int,
    cfg: ProjectConfig,
) -> list[dict[str, Any]]:
    """Precompute leakage-free GroupKFold feature splits once per subset."""
    gkf = GroupKFold(n_splits=cfg.p2_models.cv_folds)
    groups = train_df["unit_id"].to_numpy()
    folds: list[dict[str, Any]] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(gkf.split(train_df, train_df["rul"], groups)):
        tr_df = train_df.iloc[tr_idx].reset_index(drop=True)
        val_df = train_df.iloc[val_idx].reset_index(drop=True)

        pipe = RULFeaturePipeline(
            op_cols=cfg.regimes.op_setting_cols,
            sensor_cols=SENSOR_COLS,
            n_regimes=n_regimes,
            rolling_windows=cfg.p2_models.rolling_windows,
            flat_std_threshold=cfg.features.flat_std_threshold,
            flat_unique_threshold=cfg.features.flat_unique_threshold,
            random_state=cfg.random_seed,
        ).fit(tr_df)

        X_tr_tab, _ = pipe.transform_tabular(tr_df)
        X_val_tab, _ = pipe.transform_tabular(val_df)
        y_tr_tab = tr_df["rul"].to_numpy(dtype="float64")
        y_val_tab = val_df["rul"].to_numpy(dtype="float64")

        X_tr_seq, y_tr_seq, _ = pipe.build_sequences(
            tr_df, sequence_length=cfg.p2_models.sequence_length, last_cycle_only=False
        )
        X_val_seq, y_val_seq, _ = pipe.build_sequences(
            val_df, sequence_length=cfg.p2_models.sequence_length, last_cycle_only=False
        )

        folds.append(
            {
                "fold": fold_idx,
                "X_tr_tab": X_tr_tab,
                "y_tr_tab": y_tr_tab,
                "X_val_tab": X_val_tab,
                "y_val_tab": y_val_tab,
                "X_tr_seq": X_tr_seq,
                "y_tr_seq": y_tr_seq,
                "X_val_seq": X_val_seq,
                "y_val_seq": y_val_seq,
            }
        )
    return folds


def _run_tabular_cv(
    model_name: str,
    folds: list[dict[str, Any]],
    cfg: ProjectConfig,
) -> tuple[dict[str, Any], dict[str, float]]:
    best_params: dict[str, Any] = {}
    best_metrics: dict[str, float] = {"rmse": float("inf")}
    rul_cap = float(cfg.data.rul_cap)

    for params in _tabular_param_grid(model_name, cfg):
        fold_metrics: list[dict[str, float]] = []
        for fold in folds:
            est = _build_sklearn_estimator(model_name, params, seed=cfg.random_seed)
            est.fit(fold["X_tr_tab"], fold["y_tr_tab"])
            preds = np.clip(est.predict(fold["X_val_tab"]), 0.0, rul_cap)
            fold_metrics.append(evaluate_predictions(fold["y_val_tab"], preds))

        mean_metrics = {k: float(np.mean([m[k] for m in fold_metrics])) for k in fold_metrics[0]}
        if mean_metrics["rmse"] < best_metrics["rmse"]:
            best_metrics = mean_metrics
            best_params = params

    return best_params, best_metrics


def _run_rnn_cv(
    folds: list[dict[str, Any]],
    cfg: ProjectConfig,
) -> tuple[dict[str, Any], dict[str, float]]:
    p2 = cfg.p2_models
    input_dim = int(folds[0]["X_tr_seq"].shape[-1])
    best_params: dict[str, Any] = {}
    best_metrics: dict[str, float] = {"rmse": float("inf")}

    # Keep RNN grid focused and use 3 GroupKFold splits to stay fast and deterministic
    rnn_folds = folds[: min(3, len(folds))]
    candidates = list(itertools.product(p2.rnn_hidden_sizes, p2.rnn_lr_grid))

    for hidden_size, lr in candidates:
        fold_metrics: list[dict[str, float]] = []
        best_epochs: list[int] = []
        for fold in rnn_folds:
            trainer = PyTorchGRUTrainer(
                input_dim=input_dim,
                hidden_size=hidden_size,
                num_layers=p2.rnn_num_layers,
                dropout=p2.rnn_dropout,
                lr=lr,
                batch_size=p2.rnn_batch_size,
                max_epochs=p2.rnn_max_epochs,
                patience=p2.rnn_patience,
                rul_cap=cfg.data.rul_cap,
                device=p2.rnn_device,
                random_state=cfg.random_seed + int(fold["fold"]),
            ).fit(
                fold["X_tr_seq"],
                fold["y_tr_seq"],
                X_val=fold["X_val_seq"],
                y_val=fold["y_val_seq"],
            )
            preds = trainer.predict(fold["X_val_seq"])
            fold_metrics.append(evaluate_predictions(fold["y_val_seq"], preds))
            best_epochs.append(trainer.best_epoch_)

        mean_metrics = {k: float(np.mean([m[k] for m in fold_metrics])) for k in fold_metrics[0]}
        if mean_metrics["rmse"] < best_metrics["rmse"]:
            best_metrics = mean_metrics
            best_params = {
                "hidden_size": int(hidden_size),
                "num_layers": int(p2.rnn_num_layers),
                "dropout": float(p2.rnn_dropout),
                "lr": float(lr),
                "epochs": max(1, int(round(float(np.median(best_epochs))))),
            }

    return best_params, best_metrics


def _load_cached_model_result(
    subset: str,
    model_name: str,
    subset_dir: Path,
    experiment_name: str,
) -> ModelTrainingResult | None:
    """Recover an already-trained model result from disk metadata or local MLflow runs."""
    ext = ".pt" if model_name == "gru_rnn" else ".joblib"
    artifact_path = subset_dir / f"{model_name}{ext}"
    if not artifact_path.exists():
        return None

    meta_path = subset_dir / f"{model_name}_cv.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return ModelTrainingResult(
            subset=subset,
            model_name=model_name,
            best_params=dict(meta["best_params"]),
            cv_rmse=float(meta["cv_rmse"]),
            cv_mae=float(meta["cv_mae"]),
            cv_nasa_score=float(meta["cv_nasa_score"]),
            artifact_path=artifact_path,
        )

    import mlflow  # training-only dependency, kept out of the serving import path

    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is None:
        return None

    runs = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        filter_string=f"params.subset = '{subset}' AND params.model_name = '{model_name}'",
        order_by=["start_time DESC"],
        max_results=1,
    )
    if runs.empty:
        return None

    row = runs.iloc[0]
    best_params: dict[str, Any] = {}
    for col in runs.columns:
        if col.startswith("params.hp_") and pd.notna(row[col]):
            key = col.removeprefix("params.hp_")
            raw_val = str(row[col])
            try:
                best_params[key] = json.loads(raw_val)
            except json.JSONDecodeError:
                best_params[key] = raw_val

    res = ModelTrainingResult(
        subset=subset,
        model_name=model_name,
        best_params=best_params,
        cv_rmse=float(row["metrics.cv_rmse"]),
        cv_mae=float(row["metrics.cv_mae"]),
        cv_nasa_score=float(row["metrics.cv_nasa_score"]),
        artifact_path=artifact_path,
    )
    meta_path.write_text(
        json.dumps(
            {
                "subset": subset,
                "model_name": model_name,
                "best_params": res.best_params,
                "cv_rmse": res.cv_rmse,
                "cv_mae": res.cv_mae,
                "cv_nasa_score": res.cv_nasa_score,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return res


def train_subset_models(
    subset: str,
    train_df: pd.DataFrame,
    cfg: ProjectConfig,
    log_mlflow: bool = True,
    force: bool = False,
) -> SubsetTrainingSummary:
    """Run GroupKFold CV model selection on one subset, fit final models, and persist artifacts."""
    n_regimes = (
        cfg.regimes.expected_regimes_multi if subset in cfg.regimes.multi_regime_subsets else 1
    )
    subset_dir = cfg.p2_models.models_dir / subset
    subset_dir.mkdir(parents=True, exist_ok=True)
    pipeline_path = subset_dir / "feature_pipeline.joblib"

    cached_results: dict[str, ModelTrainingResult] = {}
    if not force and pipeline_path.exists():
        for model_name in MODEL_NAMES:
            cached = _load_cached_model_result(
                subset=subset,
                model_name=model_name,
                subset_dir=subset_dir,
                experiment_name=cfg.p2_models.mlflow_experiment_name,
            )
            if cached is not None:
                cached_results[model_name] = cached

    missing_models = [m for m in MODEL_NAMES if m not in cached_results]
    if not missing_models:
        results = [cached_results[m] for m in MODEL_NAMES]
        print(
            f"  [{subset}] All {len(results)} models already saved; skipping retrain.",
            flush=True,
        )
    else:
        folds = _prepare_cv_folds(train_df, n_regimes=n_regimes, cfg=cfg)

        if pipeline_path.exists() and not force:
            full_pipeline = joblib.load(pipeline_path)
        else:
            full_pipeline = RULFeaturePipeline(
                op_cols=cfg.regimes.op_setting_cols,
                sensor_cols=SENSOR_COLS,
                n_regimes=n_regimes,
                rolling_windows=cfg.p2_models.rolling_windows,
                flat_std_threshold=cfg.features.flat_std_threshold,
                flat_unique_threshold=cfg.features.flat_unique_threshold,
                random_state=cfg.random_seed,
            ).fit(train_df)
            joblib.dump(full_pipeline, pipeline_path)

        need_tab = any(m != "gru_rnn" for m in missing_models)
        need_seq = "gru_rnn" in missing_models
        if need_tab:
            X_full_tab, _ = full_pipeline.transform_tabular(train_df)
            y_full_tab = train_df["rul"].to_numpy(dtype="float64")
        if need_seq:
            X_full_seq, y_full_seq, _ = full_pipeline.build_sequences(
                train_df, sequence_length=cfg.p2_models.sequence_length, last_cycle_only=False
            )

        results = []
        for model_name in MODEL_NAMES:
            if model_name in cached_results:
                res = cached_results[model_name]
                results.append(res)
                print(
                    f"  [{subset}] {model_name}: cached (cv_rmse={res.cv_rmse:.3f})",
                    flush=True,
                )
                continue

            if model_name == "gru_rnn":
                best_params, cv_metrics = _run_rnn_cv(folds, cfg)
                final_rnn = PyTorchGRUTrainer(
                    input_dim=int(X_full_seq.shape[-1]),
                    hidden_size=best_params["hidden_size"],
                    num_layers=best_params["num_layers"],
                    dropout=best_params["dropout"],
                    lr=best_params["lr"],
                    batch_size=cfg.p2_models.rnn_batch_size,
                    max_epochs=best_params["epochs"],
                    patience=cfg.p2_models.rnn_patience,
                    rul_cap=cfg.data.rul_cap,
                    device=cfg.p2_models.rnn_device,
                    random_state=cfg.random_seed,
                ).fit(X_full_seq, y_full_seq)
                artifact_path = subset_dir / f"{model_name}.pt"
                final_rnn.save(artifact_path)
            else:
                best_params, cv_metrics = _run_tabular_cv(model_name, folds, cfg)
                est = _build_sklearn_estimator(model_name, best_params, seed=cfg.random_seed)
                est.fit(X_full_tab, y_full_tab)
                artifact_path = subset_dir / f"{model_name}.joblib"
                joblib.dump(est, artifact_path)

            res = ModelTrainingResult(
                subset=subset,
                model_name=model_name,
                best_params=best_params,
                cv_rmse=cv_metrics["rmse"],
                cv_mae=cv_metrics["mae"],
                cv_nasa_score=cv_metrics["nasa_score"],
                artifact_path=artifact_path,
            )
            (subset_dir / f"{model_name}_cv.json").write_text(
                json.dumps(
                    {
                        "subset": subset,
                        "model_name": model_name,
                        "best_params": res.best_params,
                        "cv_rmse": res.cv_rmse,
                        "cv_mae": res.cv_mae,
                        "cv_nasa_score": res.cv_nasa_score,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            results.append(res)
            print(
                f"  [{subset}] {model_name}: cv_rmse={res.cv_rmse:.3f}, params={best_params}",
                flush=True,
            )

            if log_mlflow:
                import mlflow  # training-only dependency

                with mlflow.start_run(run_name=f"{subset}-{model_name}"):
                    mlflow.log_params(
                        {
                            "subset": subset,
                            "model_name": model_name,
                            "n_regimes": n_regimes,
                            **{f"hp_{k}": v for k, v in best_params.items()},
                        }
                    )
                    mlflow.log_metrics(
                        {
                            "cv_rmse": res.cv_rmse,
                            "cv_mae": res.cv_mae,
                            "cv_nasa_score": res.cv_nasa_score,
                        }
                    )
                    mlflow.log_artifact(str(artifact_path))

    best_cv = min(results, key=lambda r: r.cv_rmse)
    best_meta = {
        "subset": subset,
        "best_model_name": best_cv.model_name,
        "cv_rmse": best_cv.cv_rmse,
        "best_params": best_cv.best_params,
        "artifact_file": best_cv.artifact_path.name,
        "pipeline_file": pipeline_path.name,
    }
    (subset_dir / "best_model_cv.json").write_text(
        json.dumps(best_meta, indent=2), encoding="utf-8"
    )

    return SubsetTrainingSummary(
        subset=subset,
        n_regimes=n_regimes,
        pipeline_path=pipeline_path,
        best_model_name=best_cv.model_name,
        results=results,
    )


def load_trained_bundle(
    models_dir: str | Path,
    subset: str,
    model_name: str,
    device: str = "auto",
) -> tuple[RULFeaturePipeline, Any]:
    """Load fitted RULFeaturePipeline and a trained model for inference."""
    subset_dir = Path(models_dir) / subset
    pipeline: RULFeaturePipeline = joblib.load(subset_dir / "feature_pipeline.joblib")
    if model_name == "gru_rnn":
        model = PyTorchGRUTrainer.load(subset_dir / f"{model_name}.pt", device=device)
    else:
        model = joblib.load(subset_dir / f"{model_name}.joblib")
    return pipeline, model
