"""Status bands, P3 policy table and drift parsing used by the redesigned dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from turbofan_pdm.dashboard.data import (
    load_policy_costs,
    parse_drift,
    parse_policy_table,
    rul_status,
)

P3 = """### 5.1 Euros per engine, per subset

| subset | policy | EUR/engine | a | b | unplanned failure rate | mean lost life (cycles) |
| --- | --- | --- | --- | --- | --- | --- |
| FD001 | run_to_failure | 250,000.00 | 0 | 0 | 1.00 | 0.00 |
| FD001 | fixed_interval_best_I120 | 32,946.50 | 1 | 1 | 0.00 | 86.31 |
| FD001 | fixed_interval_conservative_I154 | 50,993.50 | 1 | 1 | 0.10 | 53.29 |
| FD001 | model_driven | 22,421.00 | 1 | 1 | 0.00 | 16.14 |
| FD001 | oracle_lower_bound | 20,150.00 | 1 | 1 | 0.00 | 1.00 |
"""


@pytest.mark.parametrize(
    ("rul", "status"), [(0, "red"), (30, "red"), (31, "amber"), (60, "amber"), (61, "green")]
)
def test_rul_status_bands(rul: float, status: str) -> None:
    assert rul_status(rul) == status


def test_parse_policy_table_keeps_three_policies() -> None:
    out = parse_policy_table(P3)
    assert [r["policy"] for r in out["rows"]] == ["run_to_failure", "fixed_best", "model_driven"]
    assert out["rows"][2]["eur_per_engine"] == 22421.0
    assert out["assumptions"]["unplanned_failure_eur"] == 250000  # default when prose is absent


def test_load_policy_costs_falls_back_to_json(tmp_path: Path) -> None:
    js = tmp_path / "p.json"
    js.write_text(json.dumps(parse_policy_table(P3)))
    df = load_policy_costs(tmp_path / "missing.md", js)
    assert len(df) == 3 and "planned_maintenance_eur" in df.attrs["assumptions"]
    with pytest.raises(FileNotFoundError):
        load_policy_costs(tmp_path / "missing.md", tmp_path / "nope.json")


def test_bundled_demo_policy_matches_report() -> None:
    root = Path(__file__).resolve().parents[1]
    bundled = json.loads((root / "demo_artifacts" / "p3_policy.json").read_text())
    assert (
        bundled["rows"] == parse_policy_table((root / "reports/results_p3.md").read_text())["rows"]
    )


def test_parse_drift() -> None:
    md = (
        "# t\n\n## FD001: 1 of 2 features drifted\n\n| feature | KS stat | p-value | drifted |\n"
        "| --- | --- | --- | --- |\n| s1 | 0.2 | 1e-5 | YES |\n| s2 | 0.0 | 1 | no |\n"
    )
    out = parse_drift(md)
    assert out["FD001"]["summary"] == "1 of 2 features drifted"
    assert out["FD001"]["table"]["drifted"].tolist() == [True, False]


def test_trending_sensors_picks_the_degrading_ones() -> None:
    import numpy as np
    import pandas as pd

    from turbofan_pdm.dashboard.data import sensor_label, trending_sensors

    rng = np.random.default_rng(0)
    n = 120
    eng = pd.DataFrame(
        {
            "cycle": np.arange(1, n + 1),
            "op_setting_1": 0.0,
            "sensor_4": np.linspace(1400, 1430, n) + rng.normal(0, 0.5, n),
            "sensor_7": rng.normal(550, 0.5, n),
            "sensor_1": 518.67,  # flat: ignored
        }
    )
    out = trending_sensors(eng, k=1)
    assert out["sensor"].unique().tolist() == ["sensor_4"]
    assert len(out) == n and out["rho"].iloc[0] > 0.9
    assert sensor_label("sensor_4") == "T50 · Total temperature at LPT outlet"


@pytest.mark.parametrize(
    ("p", "label"),
    [(1.0, ">99%"), (0.995, ">99%"), (0.9949, "99%"), (0.6, "60%"), (0.004, "<1%"), (0.0, "0%")],
)
def test_risk_label_caps_saturated_probabilities(p: float, label: str) -> None:
    from turbofan_pdm.dashboard.data import risk_label

    assert risk_label(p) == label


def test_eur_whole_euros_with_separators() -> None:
    from turbofan_pdm.dashboard.data import eur

    assert eur(22421.0) == "€22,421"
    assert eur(32946.5) == "€32,946"
    assert eur(250000) == "€250,000"
