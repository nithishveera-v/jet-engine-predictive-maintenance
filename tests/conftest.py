"""Shared fixtures: tiny synthetic trained bundles so API tests need no real data/models."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from turbofan_pdm.data.loader import ALL_COLS, add_piecewise_rul
from turbofan_pdm.features.pipeline import RULFeaturePipeline
from turbofan_pdm.models.rnn import PyTorchGRUTrainer

SEQ_LEN = 30


def make_engines(n_units: int = 6, n_cycles: int = 60, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[list[float]] = []
    for uid in range(1, n_units + 1):
        for cyc in range(1, n_cycles + 1):
            sensors = [
                518.67 if i in (1, 5, 10, 16, 18, 19) else 500.0 + cyc * 0.3 + rng.normal(0, 0.2)
                for i in range(1, 22)
            ]
            rows.append([uid, cyc, 0.0, 0.0, 100.0, *sensors])
    df = pd.DataFrame(rows, columns=ALL_COLS)
    df["unit_id"] = df["unit_id"].astype("int64")
    df["cycle"] = df["cycle"].astype("int64")
    return add_piecewise_rul(df, rul_cap=125)


def _write_bundle(root: Path, subset: str, model_name: str) -> None:
    train = make_engines()
    pipe = RULFeaturePipeline(n_regimes=1).fit(train)
    out = root / subset
    out.mkdir(parents=True)
    joblib.dump(pipe, out / "feature_pipeline.joblib")
    if model_name == "gru_rnn":
        X, y, _ = pipe.build_sequences(train, sequence_length=SEQ_LEN)
        model = PyTorchGRUTrainer(
            input_dim=X.shape[2], hidden_size=8, num_layers=1, dropout=0.0,
            max_epochs=2, batch_size=64, device="cpu",
        ).fit(X, y)  # fmt: skip
        model.save(out / "gru_rnn.pt")
    else:
        X, _ = pipe.transform_tabular(train)
        model = Ridge(alpha=1.0).fit(X, train["rul"].to_numpy())
        joblib.dump(model, out / f"{model_name}.joblib")
    (out / "best_model_cv.json").write_text(
        json.dumps({"subset": subset, "best_model_name": model_name, "cv_rmse": 12.5})
    )


def _write_classifier(root: Path, subset: str, threshold: float) -> None:
    """Tiny logistic classifier bundle (fails within 30 cycles) for the synthetic engines."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from turbofan_pdm.classification.bundle import ClassifierBundle, save_classifier_bundle

    train = make_engines()
    pipe = RULFeaturePipeline(n_regimes=1).fit(train)
    X, _ = pipe.transform_tabular(train)
    y = (train["rul_raw"].to_numpy() <= 30).astype(int)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(X, y)
    save_classifier_bundle(
        root, ClassifierBundle(subset, "logistic_regression", 30, threshold, pipe, model)
    )


@pytest.fixture(scope="session")
def models_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("models")
    _write_bundle(root, "FD001", "ridge")
    _write_bundle(root, "FD003", "gru_rnn")
    _write_classifier(root, "FD001", threshold=0.3)  # FD003 deliberately has no classifier
    return root
