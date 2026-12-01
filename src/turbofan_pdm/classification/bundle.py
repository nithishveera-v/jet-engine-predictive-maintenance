"""Deployable "fails within N cycles" classifier bundle (feature pipeline + model + threshold).

Written by ``scripts/run_p3.py`` per subset and loaded by the API and dashboard so the serving
flag is produced by the P3 classifier and its cost-optimal threshold, not by a RUL rule.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from turbofan_pdm.classification.models import fit_model, score_model
from turbofan_pdm.classification.pipeline import label_failure_within, make_pipeline_for
from turbofan_pdm.config import ProjectConfig
from turbofan_pdm.features.pipeline import RULFeaturePipeline

BUNDLE_FILE = "failure_classifier.joblib"
META_FILE = "failure_classifier.json"


@dataclass
class ClassifierBundle:
    subset: str
    model_name: str
    horizon_cycles: int
    threshold: float
    pipeline: RULFeaturePipeline
    model: Any

    def score_last_cycle(self, df: pd.DataFrame) -> float:
        """Score of the last observed cycle of the (single) engine in ``df``."""
        X, _ = self.pipeline.transform_tabular(df)
        last = int(np.argmax(df["cycle"].to_numpy()))
        return float(score_model(self.model, X[last : last + 1])[0])

    def flag(self, score: float) -> bool:
        return bool(score >= self.threshold)


def fit_deployable_classifier(
    train_df: pd.DataFrame,
    cfg: ProjectConfig,
    subset: str,
    n_regimes: int,
    model_name: str,
    threshold: float,
) -> ClassifierBundle:
    """Refit the chosen classifier on all training engines with the frozen threshold."""
    assert cfg.p3 is not None
    ccfg = cfg.p3.classifier
    pipe = make_pipeline_for(cfg, n_regimes).fit(train_df)
    X, _ = pipe.transform_tabular(train_df)
    y = label_failure_within(train_df["rul_raw"], ccfg.horizon_cycles)
    model = fit_model(model_name, X, y, ccfg, cfg.random_seed)
    return ClassifierBundle(subset, model_name, ccfg.horizon_cycles, float(threshold), pipe, model)


def save_classifier_bundle(models_dir: str | Path, bundle: ClassifierBundle) -> Path:
    out = Path(models_dir) / bundle.subset
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out / BUNDLE_FILE)
    meta = {
        "subset": bundle.subset,
        "model_name": bundle.model_name,
        "horizon_cycles": bundle.horizon_cycles,
        "threshold": bundle.threshold,
    }
    (out / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out / BUNDLE_FILE


def load_classifier_bundle(models_dir: str | Path, subset: str) -> ClassifierBundle | None:
    """Load the bundle for ``subset`` or return None when none has been trained."""
    path = Path(models_dir) / subset / BUNDLE_FILE
    if not path.exists():
        return None
    return joblib.load(path)


def best_model_by_pr_auc(runs: dict[str, Any]) -> str:
    """Classifier with the highest out-of-fold PR-AUC (train data only)."""
    return max(runs, key=lambda n: runs[n].cv_metrics["pr_auc"])


__all__ = [
    "ClassifierBundle",
    "best_model_by_pr_auc",
    "fit_deployable_classifier",
    "load_classifier_bundle",
    "save_classifier_bundle",
]
