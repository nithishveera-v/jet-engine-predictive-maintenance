"""Tests for dashboard data helpers (no Streamlit import)."""

from __future__ import annotations

from pathlib import Path

import pytest

from turbofan_pdm.dashboard.data import load_model_comparison, parse_results_table

SAMPLE = """# x

### Detailed Metrics (Including GroupKFold CV)

| subset | model | cv_rmse | test_rmse | test_mae | test_nasa_score | rmse_uncap | cv_selected |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FD001 | ridge | 17.61 | 18.86 | 14.18 | 685.05 | 19.98 |  |
| FD001 | gru_rnn | 12.30 | 13.93 | 9.69 | 464.86 | 15.02 | YES |
"""


def test_parse_results_table() -> None:
    df = parse_results_table(SAMPLE)
    assert len(df) == 2
    assert df["test_rmse"].tolist() == [18.86, 13.93]
    assert df["cv_selected"].tolist() == [False, True]


def test_parse_missing_table_raises() -> None:
    with pytest.raises(ValueError):
        parse_results_table("# nothing here")


def test_real_report_parses_if_present() -> None:
    path = Path("reports/results_p2.md")
    if not path.exists():
        pytest.skip("results_p2.md not present")
    df = load_model_comparison(path)
    assert set(df["subset"]) == {"FD001", "FD002", "FD003", "FD004"}
    assert df["cv_selected"].sum() == 4
