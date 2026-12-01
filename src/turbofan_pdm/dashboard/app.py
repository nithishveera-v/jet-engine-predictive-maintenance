"""Streamlit dashboard: fleet overview, per-engine RUL trend, model comparison.

Run with ``make dashboard`` (``streamlit run src/turbofan_pdm/dashboard/app.py``).
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from turbofan_pdm.api.service import RISK_HORIZON_CYCLES, ModelRegistry
from turbofan_pdm.dashboard.data import engine_trend, fleet_overview, load_model_comparison
from turbofan_pdm.demo import is_demo, resolve_raw_dir

RAW_DIR = resolve_raw_dir()
RESULTS_MD = Path(os.environ.get("TURBOFAN_RESULTS_MD", "reports/results_p2.md"))
DRIFT_MD = Path(os.environ.get("TURBOFAN_DRIFT_MD", "reports/drift.md"))


@st.cache_resource
def get_registry() -> ModelRegistry:
    # One bundle in memory at a time keeps the hosted demo well under 1 GB of RAM.
    return ModelRegistry(max_cached=1)


@st.cache_data(show_spinner="Predicting RUL for the test fleet…")
def cached_fleet(subset: str) -> pd.DataFrame:
    return fleet_overview(get_registry().get(subset), RAW_DIR, subset)


@st.cache_data(show_spinner=False)
def cached_trend(subset: str, unit_id: int) -> pd.DataFrame:
    return engine_trend(get_registry().get(subset), RAW_DIR, subset, unit_id)


def page_fleet(subset: str) -> None:
    fleet = cached_fleet(subset)
    loaded = get_registry().get(subset)
    st.caption(
        f"RUL model: **{loaded.model_name}** (best by cross-validation) · "
        f"30-cycle flag: **{fleet.attrs.get('risk_model')}** "
        f"({fleet.attrs.get('risk_source')}) · official test engines"
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Engines", len(fleet))
    c2.metric(f"At risk (fails within {RISK_HORIZON_CYCLES} cycles)", int(fleet["at_risk"].sum()))
    c3.metric("Median predicted RUL", f"{fleet['predicted_rul'].median():.0f}")
    c4.metric("Mean abs. error", f"{fleet['abs_error'].mean():.1f} cycles")
    st.subheader("Predicted RUL distribution")
    st.bar_chart(fleet["predicted_rul"].round().value_counts().sort_index())
    st.subheader("Engines, most urgent first")
    st.dataframe(
        fleet[
            ["unit_id", "cycle", "predicted_rul", "true_rul", "abs_error", "risk_score", "at_risk"]
        ].round(3),
        use_container_width=True,
        hide_index=True,
    )


def page_engine(subset: str) -> None:
    fleet = cached_fleet(subset)
    unit = st.selectbox("Engine", fleet["unit_id"].tolist())
    trend = cached_trend(subset, int(unit))
    true_last = float(fleet.loc[fleet["unit_id"] == unit, "true_rul"].iloc[0])
    last_cycle = int(trend["cycle"].max())
    trend = trend.assign(
        true_rul=(true_last + (last_cycle - trend["cycle"])).clip(upper=125),
    ).set_index("cycle")
    st.line_chart(trend[["predicted_rul", "true_rul"]])
    st.caption(
        "True RUL is the official label counted back from the final observed cycle, "
        "capped at 125 like the training target."
    )


def page_models() -> None:
    if not RESULTS_MD.exists():
        st.warning(f"{RESULTS_MD} not found. Run `make evaluate` first.")
        return
    df = load_model_comparison(RESULTS_MD)
    metric = st.radio("Metric", ["test_rmse", "test_nasa_score", "cv_rmse"], horizontal=True)
    pivot = df.pivot(index="model", columns="subset", values=metric)
    st.bar_chart(pivot)
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.caption("Source: reports/results_p2.md (official last-cycle test evaluation).")


def page_drift() -> None:
    if DRIFT_MD.exists():
        st.markdown(DRIFT_MD.read_text(encoding="utf-8"))
    else:
        st.warning(f"{DRIFT_MD} not found. Run `make drift` first.")


def main() -> None:
    st.set_page_config(page_title="Turbofan PdM", layout="wide")
    st.title("Turbofan predictive maintenance")
    reg = get_registry()
    subsets = reg.available_subsets()
    if is_demo(reg.models_dir):
        st.info(
            "Live demo: bundled lightweight models and the official C-MAPSS test sets "
            "(NASA, public domain). Simulated data, not a real fleet."
        )
    page = st.sidebar.radio(
        "View", ["Fleet overview", "Engine RUL trend", "Model comparison", "Drift"]
    )
    if page in {"Fleet overview", "Engine RUL trend"}:
        if not subsets or not RAW_DIR.exists():
            st.error(
                "No trained models or raw data found. Run `make data train`, or restore "
                "`demo_artifacts/` to use the bundled demo."
            )
            return
        subset = st.sidebar.selectbox("Subset", subsets)
        (page_fleet if page == "Fleet overview" else page_engine)(subset)
    elif page == "Model comparison":
        page_models()
    else:
        page_drift()


main()
