"""Smoke tests for Phase P2 models, GRU trainer checkpointing, and CV pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from turbofan_pdm.config import load_config
from turbofan_pdm.data.loader import ALL_COLS, OP_SETTING_COLS, SENSOR_COLS, add_piecewise_rul
from turbofan_pdm.models.rnn import PyTorchGRUTrainer
from turbofan_pdm.models.trainer import MODEL_NAMES, load_trained_bundle, train_subset_models


def _make_synthetic_train(n_units: int = 8, n_cycles: int = 45, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[list[float]] = []
    for uid in range(1, n_units + 1):
        for cyc in range(1, n_cycles + 1):
            op = [0.0, 0.0, 100.0]
            sensors = [
                518.67 if i in (1, 5, 10, 16, 18, 19) else 500.0 + cyc * 0.3 + rng.normal(0, 0.2)
                for i in range(1, 22)
            ]
            rows.append([uid, cyc, *op, *sensors])
    df = pd.DataFrame(rows, columns=ALL_COLS)
    df["unit_id"] = df["unit_id"].astype("int64")
    df["cycle"] = df["cycle"].astype("int64")
    return add_piecewise_rul(df, rul_cap=125)


def test_pytorch_gru_save_load_and_bounds(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    X_tr = rng.normal(0, 1, size=(40, 10, 6)).astype("float32")
    y_tr = rng.uniform(0, 125, size=40).astype("float32")

    trainer = PyTorchGRUTrainer(
        input_dim=6,
        hidden_size=16,
        num_layers=1,
        dropout=0.0,
        max_epochs=3,
        batch_size=16,
        rul_cap=125,
        device="cpu",
        random_state=42,
    ).fit(X_tr, y_tr)

    preds = trainer.predict(X_tr)
    assert preds.shape == (40,)
    assert (preds >= 0.0).all() and (preds <= 125.0).all()

    ckpt = tmp_path / "gru.pt"
    trainer.save(ckpt)
    loaded = PyTorchGRUTrainer.load(ckpt, device="cpu")
    assert np.allclose(preds, loaded.predict(X_tr), atol=1e-5)


def test_train_subset_models_end_to_end(tmp_path: Path) -> None:
    base_cfg = load_config("configs/default.yaml")
    # Build lightweight config override for fast unit test
    yaml_text = f"""project:
  name: turbofan-pdm-test
  random_seed: 42
data:
  url: "http://unused"
  outer_zip_sha256: "0"
  inner_zip_member: "x"
  inner_zip_sha256: "0"
  raw_dir: "{tmp_path}/raw"
  processed_dir: "{tmp_path}/processed"
  subsets: ["FD001"]
  rul_cap: 125
features:
  flat_std_threshold: 1.0e-6
  flat_unique_threshold: 1
  high_corr_threshold: 0.98
  pca_variance_target: 0.95
regimes:
  op_setting_cols: {OP_SETTING_COLS}
  multi_regime_subsets: ["FD002", "FD004"]
  kmeans_k_range: [2, 3]
  expected_regimes_multi: 6
  dbscan_eps: 0.35
  dbscan_min_samples: 10
tracking:
  mlflow_tracking_uri: "{tmp_path}/mlruns"
  experiment_name: "test-eda"
reports:
  output_dir: "{tmp_path}/reports"
  figures_dir: "{tmp_path}/reports/figures"
  eda_report_path: "{tmp_path}/reports/eda.md"
  eda_notebook_path: "{tmp_path}/notebooks/01_eda.ipynb"
  results_p2_path: "{tmp_path}/reports/results_p2.md"
p2_models:
  cv_folds: 2
  rolling_windows: [5]
  sequence_length: 10
  models_dir: "{tmp_path}/models"
  mlflow_experiment_name: "test-p2"
  lasso_alphas: [0.1]
  ridge_alphas: [1.0]
  rf_n_estimators: 10
  rf_max_depths: [4]
  rf_min_samples_leaf: [2]
  hgbr_max_iters: [10]
  hgbr_max_depths: [3]
  hgbr_learning_rates: [0.1]
  rnn_hidden_sizes: [16]
  rnn_num_layers: 1
  rnn_dropout: 0.0
  rnn_lr_grid: [0.002]
  rnn_batch_size: 32
  rnn_max_epochs: 2
  rnn_patience: 2
  rnn_device: "cpu"
"""
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(yaml_text, encoding="utf-8")
    cfg = load_config(cfg_file)
    assert len(base_cfg.data.subsets) == 4

    train_df = _make_synthetic_train(n_units=6, n_cycles=30)
    summary = train_subset_models("FD001", train_df, cfg=cfg, log_mlflow=False)
    assert summary.best_model_name in MODEL_NAMES
    assert (tmp_path / "models" / "FD001" / "best_model_cv.json").exists()

    # Re-running with force=False should reuse saved models without retraining
    summary_cached = train_subset_models("FD001", train_df, cfg=cfg, log_mlflow=False, force=False)
    assert summary_cached.best_model_name == summary.best_model_name

    for name in MODEL_NAMES:
        pipe, model = load_trained_bundle(tmp_path / "models", "FD001", name, device="cpu")
        if name == "gru_rnn":
            X_seq, _, _ = pipe.build_sequences(
                train_df[SENSOR_COLS + OP_SETTING_COLS + ["unit_id", "cycle"]],
                sequence_length=10,
                last_cycle_only=True,
            )
            preds = model.predict(X_seq)
            assert preds.shape == (6,)
        else:
            X_tab, _ = pipe.transform_tabular(train_df)
            preds = model.predict(X_tab[:5])
            assert preds.shape == (5,)
