"""Data helpers for the Streamlit dashboard (kept free of Streamlit imports for testing)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from turbofan_pdm.api.service import (
    LoadedModel,
    assess_risk,
    predict_last_cycle,
    predict_trajectory,
)
from turbofan_pdm.data.loader import get_test_last_cycles, load_test_subset

DETAILED_HEADING = "### Detailed Metrics"


def parse_results_table(markdown: str) -> pd.DataFrame:
    """Parse the 'Detailed Metrics' table of reports/results_p2.md into a DataFrame."""
    lines = markdown.splitlines()
    try:
        start = next(i for i, ln in enumerate(lines) if ln.startswith(DETAILED_HEADING))
    except StopIteration as exc:
        raise ValueError("Detailed Metrics table not found in results markdown.") from exc
    rows: list[str] = []
    for ln in lines[start + 1 :]:
        if ln.startswith("|"):
            rows.append(ln)
        elif rows:
            break  # first non-table line after the table ends it
    if len(rows) < 3:
        raise ValueError("Detailed Metrics table is empty.")
    header = [c.strip() for c in rows[0].strip("|").split("|")]
    body = [[c.strip() for c in r.strip("|").split("|")] for r in rows[2:]]
    df = pd.DataFrame(body, columns=header)
    for col in header:
        if col not in {"subset", "model", "cv_selected"}:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["cv_selected"] = df["cv_selected"].eq("YES")
    return df


def load_model_comparison(path: str | Path = "reports/results_p2.md") -> pd.DataFrame:
    return parse_results_table(Path(path).read_text(encoding="utf-8"))


def fleet_overview(loaded: LoadedModel, raw_dir: str | Path, subset: str) -> pd.DataFrame:
    """Predicted vs. true RUL for every official test engine of ``subset`` (last cycle)."""
    test_df, rul = load_test_subset(raw_dir, subset)
    last = predict_last_cycle(loaded, test_df)
    truth = get_test_last_cycles(test_df, rul)[["unit_id", "rul"]].rename(
        columns={"rul": "true_rul"}
    )
    out = last.merge(truth, on="unit_id", how="left")
    out["abs_error"] = (out["predicted_rul"] - out["true_rul"]).abs()
    flags = [
        assess_risk(loaded, test_df[test_df["unit_id"] == r.unit_id], float(r.predicted_rul))
        for r in out.itertuples()
    ]
    out["at_risk"] = [f.at_risk for f in flags]
    out["risk_score"] = [f.score for f in flags]
    out.attrs["risk_model"] = flags[0].model if flags else "none"
    out.attrs["risk_source"] = flags[0].source if flags else "none"
    return out.sort_values("predicted_rul").reset_index(drop=True)


def engine_trend(
    loaded: LoadedModel, raw_dir: str | Path, subset: str, unit_id: int
) -> pd.DataFrame:
    """Predicted RUL at every observed cycle of one official test engine."""
    test_df, _ = load_test_subset(raw_dir, subset)
    eng = test_df[test_df["unit_id"] == unit_id]
    if eng.empty:
        raise ValueError(f"Engine {unit_id} not found in {subset} test set.")
    return predict_trajectory(loaded, eng)
