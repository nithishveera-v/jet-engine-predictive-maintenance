"""Round trip and scoring of the deployable failure-classifier bundle."""

from __future__ import annotations

from pathlib import Path

from tests.conftest import make_engines

from turbofan_pdm.classification import load_classifier_bundle


def test_bundle_round_trip_and_flag(models_dir: Path) -> None:
    bundle = load_classifier_bundle(models_dir, "FD001")
    assert bundle is not None
    assert (bundle.model_name, bundle.horizon_cycles, bundle.threshold) == (
        "logistic_regression",
        30,
        0.3,
    )
    late = make_engines(n_units=1, n_cycles=60, seed=5)
    early = late[late["cycle"] <= 15]
    s_late, s_early = bundle.score_last_cycle(late), bundle.score_last_cycle(early)
    assert s_late > s_early
    assert bundle.flag(s_late) and not bundle.flag(s_early)


def test_missing_bundle_returns_none(models_dir: Path) -> None:
    assert load_classifier_bundle(models_dir, "FD003") is None
