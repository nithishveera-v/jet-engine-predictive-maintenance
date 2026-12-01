"""Demo mode: committed ``demo_artifacts/`` fallback, gz test data and the cloud entry point."""

from __future__ import annotations

import gzip
from pathlib import Path

import pandas as pd
import pytest

from turbofan_pdm.api.service import ModelRegistry
from turbofan_pdm.dashboard.data import fleet_overview
from turbofan_pdm.data.loader import SUBSET_METADATA, load_test_subset
from turbofan_pdm.demo import (
    REPO_ROOT,
    is_demo,
    resolve_models_dir,
    resolve_raw_dir,
)

DEMO = REPO_ROOT / "demo_artifacts"
pytestmark = pytest.mark.skipif(not DEMO.is_dir(), reason="demo_artifacts/ not present")


@pytest.fixture
def no_local_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run from an empty directory with no env overrides, like a fresh clone without models/."""
    for var in ("TURBOFAN_MODELS_DIR", "TURBOFAN_RAW_DIR", "TURBOFAN_FORCE_DEMO"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_falls_back_to_demo_when_models_missing(no_local_data: Path) -> None:
    assert resolve_models_dir() == DEMO / "models"
    assert resolve_raw_dir() == DEMO / "data"
    assert is_demo(resolve_models_dir())


def test_local_models_win_over_demo(no_local_data: Path) -> None:
    (no_local_data / "models" / "FD001").mkdir(parents=True)
    (no_local_data / "models" / "FD001" / "best_model_cv.json").write_text("{}")
    assert resolve_models_dir() == Path("models")
    assert not is_demo(resolve_models_dir())


def test_env_overrides(no_local_data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (no_local_data / "models" / "FD001").mkdir(parents=True)
    (no_local_data / "models" / "FD001" / "best_model_cv.json").write_text("{}")
    monkeypatch.setenv("TURBOFAN_FORCE_DEMO", "1")
    assert resolve_models_dir() == DEMO / "models"
    monkeypatch.setenv("TURBOFAN_MODELS_DIR", "/somewhere/else")
    assert resolve_models_dir() == Path("/somewhere/else")
    monkeypatch.setenv("TURBOFAN_RAW_DIR", "/raw/here")
    assert resolve_raw_dir() == Path("/raw/here")


def test_demo_size_budget_and_contents() -> None:
    files = [p for p in DEMO.rglob("*") if p.is_file()]
    assert sum(p.stat().st_size for p in files) < 25_000_000
    assert not [p for p in files if "random_forest" in p.name or p.name.startswith("train_")]


@pytest.mark.parametrize("subset", list(SUBSET_METADATA))
def test_demo_bundle_loads_and_predicts(subset: str) -> None:
    reg = ModelRegistry(DEMO / "models", max_cached=1)
    assert subset in reg.available_subsets()
    loaded = reg.get(subset)
    assert loaded.classifier is not None
    test_df, rul = load_test_subset(DEMO / "data", subset)
    assert test_df["unit_id"].nunique() == len(rul)
    assert len(reg._cache) == 1


def test_fleet_overview_from_demo_fd001() -> None:
    reg = ModelRegistry(DEMO / "models", max_cached=1)
    fleet = fleet_overview(reg.get("FD001"), DEMO / "data", "FD001")
    assert len(fleet) == 100
    assert fleet["abs_error"].mean() < 20  # sanity: GRU RMSE on FD001 is ~13
    assert fleet.attrs["risk_source"] == "p3_classifier"


def test_registry_evicts_oldest_bundle() -> None:
    reg = ModelRegistry(DEMO / "models", max_cached=1)
    reg.get("FD001")
    reg.get("FD003")
    assert list(reg._cache) == ["FD003"]


def test_gzip_twin_is_read(tmp_path: Path) -> None:
    src = DEMO / "data" / "test_FD001.txt.gz"
    (tmp_path / "test_FD001.txt.gz").write_bytes(src.read_bytes())
    (tmp_path / "RUL_FD001.txt").write_text((DEMO / "data" / "RUL_FD001.txt").read_text())
    test_df, rul = load_test_subset(tmp_path, "FD001")
    with gzip.open(src, "rt") as fh:
        assert len(test_df) == sum(1 for _ in fh)
    assert isinstance(rul, pd.Series) and len(rul) == 100


def test_streamlit_entry_point_runs_in_demo_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("TURBOFAN_FORCE_DEMO", "1")
    monkeypatch.chdir(REPO_ROOT)
    at = AppTest.from_file(str(REPO_ROOT / "streamlit_app.py"), default_timeout=120).run()
    assert not at.exception
    assert any("Jet Engine Health Monitor" in m.value for m in at.markdown)
    assert any("bundled demo models" in m.value for m in at.markdown)
    assert [t.label for t in at.tabs] == ["Fleet", "Engine", "Models", "Drift", "Maintenance cost"]
    assert not at.error
    for subset in ("FD002", "FD003", "FD004"):
        at.selectbox(key="subset").set_value(subset).run()
        assert not at.exception, subset
        assert not at.error, subset
