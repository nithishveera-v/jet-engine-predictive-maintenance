"""Fleet/trend helpers against synthetic bundles and synthetic raw files."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.conftest import make_engines

from turbofan_pdm.api.service import ModelRegistry
from turbofan_pdm.dashboard.data import engine_trend, fleet_overview


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    df = make_engines(n_units=3, n_cycles=40, seed=21).drop(columns=["rul", "rul_raw"])
    for name in ("train", "test"):
        df.to_csv(tmp_path / f"{name}_FD001.txt", sep=" ", header=False, index=False)
    (tmp_path / "RUL_FD001.txt").write_text("20\n30\n40\n")
    return tmp_path


def test_fleet_and_trend(models_dir: Path, raw_dir: Path) -> None:
    loaded = ModelRegistry(models_dir).get("FD001")
    fleet = fleet_overview(loaded, raw_dir, "FD001")
    assert len(fleet) == 3
    assert set(fleet["true_rul"]) == {20.0, 30.0, 40.0}
    assert fleet["predicted_rul"].is_monotonic_increasing
    trend = engine_trend(loaded, raw_dir, "FD001", 1)
    assert len(trend) == 40
    with pytest.raises(ValueError):
        engine_trend(loaded, raw_dir, "FD001", 99)


def test_fleet_flag_comes_from_p3_classifier(models_dir: Path, raw_dir: Path) -> None:
    fleet = fleet_overview(ModelRegistry(models_dir).get("FD001"), raw_dir, "FD001")
    assert fleet.attrs["risk_source"] == "p3_classifier"
    assert fleet.attrs["risk_model"] == "logistic_regression"
    assert fleet["risk_score"].between(0.0, 1.0).all()
    assert (fleet["at_risk"] == (fleet["risk_score"] >= 0.3)).all()
