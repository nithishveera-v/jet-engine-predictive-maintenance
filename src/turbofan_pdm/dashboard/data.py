"""Data helpers for the Streamlit dashboard (kept free of Streamlit imports for testing)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from turbofan_pdm.api.service import (
    LoadedModel,
    assess_risk,
    predict_last_cycle,
    predict_trajectory,
)
from turbofan_pdm.data.loader import (
    SENSOR_COLS,
    SENSOR_DESCRIPTIONS,
    get_test_last_cycles,
    load_test_subset,
)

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


def sensor_label(sensor: str) -> str:
    """Short C-MAPSS name plus meaning, e.g. ``"T50 · LPT outlet temperature"``."""
    desc = SENSOR_DESCRIPTIONS.get(sensor, sensor)
    short, _, rest = desc.partition(" (")
    return f"{short} · {rest.split(',')[0].rstrip(')')}" if rest else short


def trending_sensors(eng: pd.DataFrame, k: int = 4, window: int = 10) -> pd.DataFrame:
    """The ``k`` sensors of one engine that trend most with cycle, standardised and smoothed.

    Readings are z-scored within each operating regime (rounded ``op_setting_1``), so the
    multi-condition subsets FD002/FD004 show degradation rather than flight-mode jumps.
    Returns a long frame: ``cycle, sensor, label, z, rho`` (rho = Spearman with cycle).
    """
    regime = eng["op_setting_1"].round(0) if "op_setting_1" in eng else 0
    cols = [c for c in SENSOR_COLS if c in eng and eng[c].std() > 1e-6]
    grp = eng[cols].groupby(regime)
    z = ((eng[cols] - grp.transform("mean")) / grp.transform("std").replace(0, 1)).fillna(0.0)
    rho = z.corrwith(eng["cycle"], method="spearman").dropna()
    top = rho.abs().sort_values(ascending=False).index[:k]
    smooth = z[top].rolling(window, min_periods=1).mean()
    out = smooth.assign(cycle=eng["cycle"].to_numpy()).melt(
        id_vars="cycle", var_name="sensor", value_name="z"
    )
    out["label"] = out["sensor"].map(sensor_label)
    out["rho"] = out["sensor"].map(rho)
    return out


def engine_sensors(raw_dir: str | Path, subset: str, unit_id: int, k: int = 4) -> pd.DataFrame:
    test_df, _ = load_test_subset(raw_dir, subset)
    eng = test_df[test_df["unit_id"] == unit_id].sort_values("cycle").reset_index(drop=True)
    if eng.empty:
        raise ValueError(f"Engine {unit_id} not found in {subset} test set.")
    return trending_sensors(eng, k)


# --- Status bands and P3 maintenance-policy cost table -------------------------------------

RED_MAX_RUL = 30
AMBER_MAX_RUL = 60
POLICY_HEADING = "### 5.1 Euros per engine, per subset"
POLICY_LABELS = {
    "run_to_failure": "Run-to-failure",
    "fixed_best": "Best fixed interval",
    "model_driven": "Model-driven",
}


def rul_status(rul: float) -> str:
    """Status band for a predicted RUL: red <= 30 cycles, amber 31-60, green above."""
    if rul <= RED_MAX_RUL:
        return "red"
    if rul <= AMBER_MAX_RUL:
        return "amber"
    return "green"


RISK_CAP = 0.995


def risk_label(p: float) -> str:
    """Failure probability as a whole percentage, capped: '>99%' at or above 0.995."""
    if p >= RISK_CAP:
        return ">99%"
    if 0 < p < 0.005:
        return "<1%"
    return f"{p * 100:.0f}%"


def eur(value: float) -> str:
    """Whole euros with thousands separators, e.g. €22,421."""
    return f"€{value:,.0f}"


def _policy_key(name: str) -> str | None:
    if name == "run_to_failure":
        return "run_to_failure"
    if name.startswith("fixed_interval_best"):
        return "fixed_best"
    if name == "model_driven":
        return "model_driven"
    return None  # conservative / per-row threshold / oracle rows are not charted


def parse_policy_table(markdown: str) -> dict:
    """Parse section 5.1 of reports/results_p3.md into per-engine policy costs (EUR)."""
    lines = markdown.splitlines()
    try:
        start = next(i for i, ln in enumerate(lines) if ln.startswith(POLICY_HEADING))
    except StopIteration as exc:
        raise ValueError("Policy cost table (section 5.1) not found.") from exc
    rows = []
    for ln in lines[start + 1 :]:
        if ln.startswith("|"):
            rows.append([c.strip() for c in ln.strip("|").split("|")])
        elif rows:
            break
    records = []
    for r in rows[2:]:
        key = _policy_key(r[1])
        if key is not None:
            records.append(
                {
                    "subset": r[0],
                    "policy": key,
                    "eur_per_engine": float(r[2].replace(",", "")),
                    "unplanned_rate": float(r[5]),
                    "lost_life_cycles": float(r[6]),
                }
            )
    if not records:
        raise ValueError("Policy cost table is empty.")
    text = "\n".join(lines)
    m = re.search(
        r"planned maintenance EUR ([\d,]+), unplanned in-service failure EUR ([\d,]+).*?"
        r"EUR ([\d,]+) per cycle",
        text,
        flags=re.S,
    )
    nums = [int(g.replace(",", "")) for g in m.groups()] if m else [20000, 250000, 150]
    return {
        "source": "reports/results_p3.md, section 5.1",
        "assumptions": {
            "planned_maintenance_eur": nums[0],
            "unplanned_failure_eur": nums[1],
            "lost_life_eur_per_cycle": nums[2],
        },
        "rows": records,
    }


def load_policy_costs(
    md_path: str | Path = "reports/results_p3.md",
    json_path: str | Path | None = None,
) -> pd.DataFrame:
    """Policy cost table from the P3 report, else from the bundled demo JSON.

    The returned frame carries the cost assumptions in ``.attrs['assumptions']``.
    """
    md, js = Path(md_path), Path(json_path) if json_path else None
    if md.exists():
        payload = parse_policy_table(md.read_text(encoding="utf-8"))
    elif js is not None and js.exists():
        payload = json.loads(js.read_text(encoding="utf-8"))
    else:
        raise FileNotFoundError(f"{md} not found and no bundled policy JSON available.")
    df = pd.DataFrame(payload["rows"])
    df.attrs["assumptions"] = payload["assumptions"]
    return df


def parse_drift(markdown: str) -> dict[str, dict]:
    """Split reports/drift.md into ``{subset: {"summary": str, "table": DataFrame}}``."""
    out: dict[str, dict] = {}
    for block in re.split(r"^## ", markdown, flags=re.M)[1:]:
        head, _, rest = block.partition("\n")
        subset = head.split(":")[0].strip()
        rows = [ln for ln in rest.splitlines() if ln.startswith("|")]
        if len(rows) < 3:
            continue
        cols = [c.strip() for c in rows[0].strip("|").split("|")]
        body = [[c.strip() for c in r.strip("|").split("|")] for r in rows[2:]]
        table = pd.DataFrame(body, columns=cols)
        table["KS stat"] = pd.to_numeric(table["KS stat"], errors="coerce")
        table["drifted"] = table["drifted"].eq("YES")
        out[subset] = {"summary": head.split(":", 1)[1].strip(), "table": table}
    return out
