"""Leakage-free GroupKFold-by-engine evaluation of the 'fails within N cycles' classifiers."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from turbofan_pdm.classification.models import CLASSIFIER_NAMES, fit_model, score_model
from turbofan_pdm.classification.threshold import binary_metrics, cost_optimal_threshold
from turbofan_pdm.config import ProjectConfig
from turbofan_pdm.data.loader import SENSOR_COLS
from turbofan_pdm.features.pipeline import RULFeaturePipeline


@dataclass
class FoldData:
    """Features of one GroupKFold split, built from a pipeline fitted on that fold's train part."""

    fold: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    X_train: np.ndarray
    X_val: np.ndarray


@dataclass
class ClassifierRun:
    """Everything produced for one subset and one model."""

    model_name: str
    oof_scores: np.ndarray
    threshold: float
    cost_curve: pd.DataFrame
    cv_metrics: dict[str, float]
    test_scores: np.ndarray
    test_metrics: dict[str, float]
    test_last_metrics: dict[str, float]
    default_threshold_test_metrics: dict[str, float] = field(default_factory=dict)


def label_failure_within(rul_raw: pd.Series | np.ndarray, horizon: int) -> np.ndarray:
    """1 if the engine fails within ``horizon`` cycles of this row (uncapped true RUL)."""
    return (np.asarray(rul_raw) <= horizon).astype(int)


def make_pipeline_for(cfg: ProjectConfig, n_regimes: int) -> RULFeaturePipeline:
    return RULFeaturePipeline(
        op_cols=cfg.regimes.op_setting_cols,
        sensor_cols=SENSOR_COLS,
        n_regimes=n_regimes,
        rolling_windows=cfg.p2_models.rolling_windows,
        flat_std_threshold=cfg.features.flat_std_threshold,
        flat_unique_threshold=cfg.features.flat_unique_threshold,
        random_state=cfg.random_seed,
    )


def prepare_folds(train_df: pd.DataFrame, cfg: ProjectConfig, n_regimes: int) -> list[FoldData]:
    """GroupKFold by engine; the feature pipeline is fitted on each fold's training engines only."""
    assert cfg.p3 is not None
    gkf = GroupKFold(n_splits=cfg.p3.classifier.cv_folds)
    folds: list[FoldData] = []
    for k, (tr, va) in enumerate(gkf.split(train_df, groups=train_df["unit_id"])):
        tr_df = train_df.iloc[tr].reset_index(drop=True)
        va_df = train_df.iloc[va].reset_index(drop=True)
        pipe = make_pipeline_for(cfg, n_regimes).fit(tr_df)
        X_tr, _ = pipe.transform_tabular(tr_df)
        X_va, _ = pipe.transform_tabular(va_df)
        folds.append(FoldData(k, tr, va, X_tr, X_va))
    return folds


def run_classifiers(
    train_df: pd.DataFrame,
    test_df_labelled: pd.DataFrame,
    folds: list[FoldData],
    cfg: ProjectConfig,
    n_regimes: int,
    cost_fn: float,
    cost_fp: float,
    model_names: tuple[str, ...] = CLASSIFIER_NAMES,
) -> dict[str, ClassifierRun]:
    """Out-of-fold scores, cost-optimal threshold and held-out test evaluation per model.

    ``train_df`` needs ``rul_raw`` and ``unit_id``; ``test_df_labelled`` needs ``rul_raw``
    (true remaining life at every test cycle, from the NASA RUL file) and ``unit_id``/``cycle``.
    The threshold is chosen on out-of-fold training scores only and then frozen for the test set.
    """
    assert cfg.p3 is not None
    ccfg = cfg.p3.classifier
    test_df_labelled = test_df_labelled.reset_index(drop=True)
    seed = cfg.random_seed
    y_train = label_failure_within(train_df["rul_raw"], ccfg.horizon_cycles)
    y_test = label_failure_within(test_df_labelled["rul_raw"], ccfg.horizon_cycles)
    last_idx = test_df_labelled.groupby("unit_id")["cycle"].idxmax().to_numpy()

    full_pipe = make_pipeline_for(cfg, n_regimes).fit(train_df)
    X_train_full, _ = full_pipe.transform_tabular(train_df)
    X_test, _ = full_pipe.transform_tabular(test_df_labelled)

    runs: dict[str, ClassifierRun] = {}
    for name in model_names:
        oof = np.full(len(train_df), np.nan)
        for fd in folds:
            model = fit_model(name, fd.X_train, y_train[fd.train_idx], ccfg, seed)
            oof[fd.val_idx] = score_model(model, fd.X_val)
        thr, curve = cost_optimal_threshold(
            y_train, oof, cost_fn, cost_fp, ccfg.threshold_candidates
        )
        cv_metrics = binary_metrics(y_train, oof, thr, cost_fn, cost_fp)

        final = fit_model(name, X_train_full, y_train, ccfg, seed)
        test_scores = score_model(final, X_test)
        default_thr = 0.5 if name != "svm_rbf" else 0.0
        runs[name] = ClassifierRun(
            model_name=name,
            oof_scores=oof,
            threshold=thr,
            cost_curve=curve,
            cv_metrics=cv_metrics,
            test_scores=test_scores,
            test_metrics=binary_metrics(y_test, test_scores, thr, cost_fn, cost_fp),
            test_last_metrics=binary_metrics(
                y_test[last_idx], test_scores[last_idx], thr, cost_fn, cost_fp
            ),
            default_threshold_test_metrics=binary_metrics(
                y_test, test_scores, default_thr, cost_fn, cost_fp
            ),
        )
    return runs
