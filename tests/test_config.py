"""Tests for YAML configuration loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from turbofan_pdm.config import load_config


def test_load_default_config() -> None:
    cfg = load_config("configs/default.yaml")
    assert cfg.name == "turbofan-pdm"
    assert cfg.data.rul_cap == 125
    assert cfg.data.subsets == ["FD001", "FD002", "FD003", "FD004"]
    assert cfg.regimes.expected_regimes_multi == 6
    assert cfg.tracking.mlflow_tracking_uri == "./mlruns"


def test_load_missing_config_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")


def test_load_p3_config_costs_and_policy() -> None:
    cfg = load_config("configs/default.yaml")
    assert cfg.p3 is not None
    assert cfg.p3.classifier.horizon_cycles == 30
    assert cfg.p3.costs.unplanned_failure_eur > cfg.p3.costs.planned_maintenance_eur > 0
    assert cfg.p3.policy.primary_model in {"logistic_regression", "svm_rbf", "random_forest"}
