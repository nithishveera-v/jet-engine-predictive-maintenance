"""Classifier factories: logistic regression, RBF SVM, random forest."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from turbofan_pdm.config import ClassifierConfig

CLASSIFIER_NAMES: tuple[str, ...] = ("logistic_regression", "svm_rbf", "random_forest")


def build_classifier(name: str, cfg: ClassifierConfig, seed: int) -> Any:
    """Build an unfitted estimator. Linear and SVM models are scaled; the forest is not."""
    if name == "logistic_regression":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=cfg.logreg_c, max_iter=cfg.logreg_max_iter, random_state=seed),
        )
    if name == "svm_rbf":
        gamma: str | float = cfg.svm_gamma
        return make_pipeline(StandardScaler(), SVC(C=cfg.svm_c, gamma=gamma, kernel="rbf"))
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=cfg.rf_n_estimators,
            max_depth=cfg.rf_max_depth,
            min_samples_leaf=cfg.rf_min_samples_leaf,
            n_jobs=-1,
            random_state=seed,
        )
    raise ValueError(f"Unknown classifier '{name}'. Expected one of {CLASSIFIER_NAMES}.")


def fit_model(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    cfg: ClassifierConfig,
    seed: int,
) -> Any:
    """Fit a classifier; the SVM trains on a seeded random subsample (it scales as O(n^2))."""
    model = build_classifier(name, cfg, seed)
    if name == "svm_rbf" and len(y) > cfg.svm_max_train_rows:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(y), size=cfg.svm_max_train_rows, replace=False))
        X, y = X[idx], y[idx]
    if len(np.unique(y)) < 2:
        raise ValueError("Training labels contain a single class; cannot fit a classifier.")
    model.fit(X, y)
    return model


def score_model(model: Any, X: np.ndarray) -> np.ndarray:
    """Continuous score, higher = more likely to fail soon.

    Probability for logistic regression and the forest; signed distance to the hyperplane for
    the SVM (not a probability, but monotone in risk, which is all PR-AUC and thresholds need).
    """
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X)[:, 1], dtype="float64")
    return np.asarray(model.decision_function(X), dtype="float64")
