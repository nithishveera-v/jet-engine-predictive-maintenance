"""Tests for the KS drift check and report rendering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from turbofan_pdm.monitoring.drift import ks_drift, render_html, render_markdown, to_frame


def _frames(shift: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"a": rng.normal(0, 1, 2000), "b": rng.normal(5, 2, 2000)})
    cur = pd.DataFrame({"a": rng.normal(shift, 1, 2000), "b": rng.normal(5, 2, 2000)})
    return ref, cur


def test_detects_shifted_feature_only() -> None:
    ref, cur = _frames(shift=1.0)
    rows = {r.feature: r for r in ks_drift(ref, cur, ["a", "b"])}
    assert rows["a"].drifted and rows["a"].ks_stat > 0.3
    assert not rows["b"].drifted


def test_no_drift_on_identical_distribution() -> None:
    ref, cur = _frames(shift=0.0)
    assert not any(r.drifted for r in ks_drift(ref, cur, ["a", "b"]))


def test_effect_size_floor_suppresses_tiny_shift() -> None:
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"a": rng.normal(0, 1, 200_000)})
    cur = pd.DataFrame({"a": rng.normal(0.02, 1, 200_000)})
    (row,) = ks_drift(ref, cur, ["a"])
    assert row.p_value < 0.05 / 1  # significant...
    assert not row.drifted  # ...but too small to flag


def test_validation_errors() -> None:
    ref, cur = _frames(0.0)
    with pytest.raises(ValueError):
        ks_drift(ref, cur, [])
    with pytest.raises(ValueError):
        ks_drift(ref, cur.iloc[0:0], ["a"])


def test_reports_render() -> None:
    ref, cur = _frames(1.0)
    results = {"FDX": ks_drift(ref, cur, ["a", "b"])}
    md = render_markdown(results, "ctx")
    html = render_html(results, "ctx <b>")
    assert "FDX: 1 of 2 features drifted" in md
    assert "<tr class='d'><td>a</td>" in html
    assert "&lt;b&gt;" in html  # context is escaped
    assert list(to_frame(results["FDX"]).columns)[:2] == ["feature", "ks_stat"]
