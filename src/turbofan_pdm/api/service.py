"""Model registry and inference helpers shared by the API and the dashboard.

Loads the best model per subset (chosen by GroupKFold CV in P2) from ``models_dir`` and
exposes last-cycle and full-trajectory RUL prediction. Model code is only *loaded* here.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from turbofan_pdm.classification.bundle import ClassifierBundle, load_classifier_bundle
from turbofan_pdm.data.loader import SUBSET_METADATA
from turbofan_pdm.demo import resolve_models_dir
from turbofan_pdm.features.pipeline import RULFeaturePipeline
from turbofan_pdm.models.trainer import load_trained_bundle

SEQUENCE_LENGTH = 30  # must match p2_models.sequence_length used at training time
RISK_HORIZON_CYCLES = 30
DEFAULT_MODELS_DIR = "models"


def default_models_dir() -> Path:
    """``TURBOFAN_MODELS_DIR``, else ``models/``, else the committed ``demo_artifacts/models``."""
    return resolve_models_dir()


class ModelNotAvailableError(RuntimeError):
    """Raised when no trained model bundle exists for a subset."""


@dataclass
class LoadedModel:
    subset: str
    model_name: str
    cv_rmse: float | None
    pipeline: RULFeaturePipeline
    model: Any
    classifier: ClassifierBundle | None = None

    @property
    def is_sequence_model(self) -> bool:
        return self.model_name == "gru_rnn"


class ModelRegistry:
    """Lazy, thread-safe cache of the best trained bundle per C-MAPSS subset."""

    def __init__(
        self,
        models_dir: str | Path | None = None,
        device: str = "cpu",
        max_cached: int | None = None,
    ) -> None:
        self.models_dir = Path(models_dir) if models_dir is not None else default_models_dir()
        self.device = device
        self.max_cached = max_cached  # keep at most this many bundles in memory (oldest evicted)
        self._cache: dict[str, LoadedModel] = {}
        self._lock = threading.Lock()

    def _best_meta(self, subset: str) -> dict[str, Any]:
        path = self.models_dir / subset / "best_model_cv.json"
        if not path.exists():
            raise ModelNotAvailableError(f"No trained model for {subset} in {self.models_dir}.")
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)

    def available_subsets(self) -> list[str]:
        return [
            s
            for s in SUBSET_METADATA
            if (self.models_dir / s / "best_model_cv.json").exists()
            and (self.models_dir / s / "feature_pipeline.joblib").exists()
        ]

    def describe(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for subset in self.available_subsets():
            meta = self._best_meta(subset)
            out[subset] = {
                "model": meta["best_model_name"],
                "cv_rmse": meta.get("cv_rmse"),
                "loaded": subset in self._cache,
            }
        return out

    def get(self, subset: str) -> LoadedModel:
        with self._lock:
            if subset in self._cache:
                return self._cache[subset]
            meta = self._best_meta(subset)
            name = str(meta["best_model_name"])
            pipeline, model = load_trained_bundle(self.models_dir, subset, name, device=self.device)
            clf = load_classifier_bundle(self.models_dir, subset)
            loaded = LoadedModel(subset, name, meta.get("cv_rmse"), pipeline, model, clf)
            while self.max_cached and len(self._cache) >= self.max_cached:
                self._cache.pop(next(iter(self._cache)))
            self._cache[subset] = loaded
            return loaded


RISK_SOURCE_CLASSIFIER = "p3_classifier"
RISK_SOURCE_FALLBACK = "rul_threshold_fallback"


@dataclass
class RiskResult:
    at_risk: bool
    source: str
    model: str
    score: float | None


def assess_risk(loaded: LoadedModel, df: pd.DataFrame, predicted_rul: float) -> RiskResult:
    """30-cycle failure flag for one engine.

    Uses the P3 classifier with its cost-optimal threshold when a bundle exists for the subset;
    otherwise falls back to ``predicted_rul <= 30`` and says so in ``source``.
    """
    clf = loaded.classifier
    if clf is None:
        return RiskResult(
            predicted_rul <= RISK_HORIZON_CYCLES, RISK_SOURCE_FALLBACK, "rul_threshold", None
        )
    score = clf.score_last_cycle(df)
    return RiskResult(clf.flag(score), RISK_SOURCE_CLASSIFIER, clf.model_name, round(score, 4))


def predict_trajectory(loaded: LoadedModel, df: pd.DataFrame) -> pd.DataFrame:
    """Predict RUL at every cycle of every engine in ``df``.

    ``df`` needs unit_id, cycle, op_setting_1..3 and sensor_1..21. Returns a frame with
    unit_id, cycle and predicted_rul, sorted by (unit_id, cycle).
    """
    if loaded.is_sequence_model:
        X, _, meta = loaded.pipeline.build_sequences(df, sequence_length=SEQUENCE_LENGTH)
        preds = np.asarray(loaded.model.predict(X), dtype="float64")
        out = meta[["unit_id", "cycle"]].copy()
    else:
        X, _ = loaded.pipeline.transform_tabular(df)
        preds = np.asarray(loaded.model.predict(X), dtype="float64")
        out = df[["unit_id", "cycle"]].copy()
    out["predicted_rul"] = np.clip(preds, 0.0, None)
    return out.sort_values(["unit_id", "cycle"]).reset_index(drop=True)


def predict_last_cycle(loaded: LoadedModel, df: pd.DataFrame) -> pd.DataFrame:
    """Predict RUL at the last observed cycle of each engine (one row per engine)."""
    traj = predict_trajectory(loaded, df)
    idx = traj.groupby("unit_id")["cycle"].idxmax()
    return traj.loc[idx].reset_index(drop=True)
