"""Jet Engine Health Monitor: Streamlit dashboard (fleet, engine, models, drift, cost).

Run with ``make dashboard`` (``streamlit run src/turbofan_pdm/dashboard/app.py``).
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from turbofan_pdm.api.service import RISK_HORIZON_CYCLES, ModelRegistry
from turbofan_pdm.dashboard import theme
from turbofan_pdm.dashboard.data import (
    AMBER_MAX_RUL,
    POLICY_LABELS,
    RED_MAX_RUL,
    engine_trend,
    fleet_overview,
    load_model_comparison,
    load_policy_costs,
    parse_drift,
    rul_status,
)
from turbofan_pdm.demo import demo_dir, is_demo, resolve_raw_dir

RAW_DIR = resolve_raw_dir()
RESULTS_MD = Path(os.environ.get("TURBOFAN_RESULTS_MD", "reports/results_p2.md"))
P3_MD = Path(os.environ.get("TURBOFAN_P3_MD", "reports/results_p3.md"))
DRIFT_MD = Path(os.environ.get("TURBOFAN_DRIFT_MD", "reports/drift.md"))
RUL_CAP = 125
STATUS_LABEL = {"red": "Critical", "amber": "Watch", "green": "Healthy"}
METRICS = {
    "test_rmse": "Test RMSE (cycles, lower is better)",
    "test_nasa_score": "Test NASA score (lower is better)",
    "cv_rmse": "Cross-validated RMSE (cycles)",
}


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


def _bands(fig: go.Figure, axis: str, top: float) -> None:
    """Shade the red / amber / green RUL bands on a Plotly axis."""
    spans = [
        (0, RED_MAX_RUL, theme.RED),
        (RED_MAX_RUL, AMBER_MAX_RUL, theme.AMBER),
        (AMBER_MAX_RUL, top, theme.GREEN),
    ]
    for lo, hi, color in spans:
        kw = {"y0": lo, "y1": hi} if axis == "y" else {"x0": lo, "x1": hi}
        (fig.add_hrect if axis == "y" else fig.add_vrect)(
            fillcolor=color, opacity=0.10, line_width=0, layer="below", **kw
        )


def _kpis(cards: list[tuple[str, str, str, str]]) -> None:
    for col, card in zip(st.columns(len(cards)), cards, strict=True):
        col.markdown(theme.kpi_html(*card), unsafe_allow_html=True)


def _html_table(df: pd.DataFrame) -> str:
    head = "".join(f"<th>{c}</th>" for c in df.columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>"
        for row in df.itertuples(index=False)
    )
    return f'<div class="jh-scroll"><table class="jh-table"><tr>{head}</tr>{body}</table></div>'


def tab_fleet(subset: str) -> None:
    fleet = cached_fleet(subset)
    loaded = get_registry().get(subset)
    fleet = fleet.assign(status=fleet["predicted_rul"].map(rul_status))
    n = {s: int((fleet["status"] == s).sum()) for s in STATUS_LABEL}
    st.markdown(
        f'<div class="jh-note">RUL model <b>{loaded.model_name}</b> (best by cross-validation) · '
        f"30-cycle flag <b>{fleet.attrs.get('risk_model')}</b> ({fleet.attrs.get('risk_source')})"
        " · official test engines</div>",
        unsafe_allow_html=True,
    )
    _kpis(
        [
            ("Engines in fleet", str(len(fleet)), "amber", f"{subset} official test set"),
            ("Critical", str(n["red"]), "red", f"predicted RUL ≤ {RED_MAX_RUL} cycles"),
            ("Watch", str(n["amber"]), "amber", f"RUL {RED_MAX_RUL + 1}-{AMBER_MAX_RUL} cycles"),
            ("Healthy", str(n["green"]), "green", f"RUL > {AMBER_MAX_RUL} cycles"),
            (
                "Mean abs. error",
                f"{fleet['abs_error'].mean():.1f}",
                "amber",
                "cycles vs official RUL",
            ),
        ]
    )
    st.markdown("#### Predicted RUL distribution")
    fig = go.Figure(
        go.Histogram(
            x=fleet["predicted_rul"],
            xbins={"start": 0, "end": RUL_CAP + 5, "size": 5},
            marker={"color": theme.AMBER, "line": {"color": theme.NAVY, "width": 1}},
            hovertemplate="RUL %{x} cycles<br>%{y} engines<extra></extra>",
        )
    )
    _bands(fig, "x", RUL_CAP + 5)
    fig.update_layout(xaxis_title="Predicted RUL (cycles)", yaxis_title="Engines", bargap=0.05)
    st.plotly_chart(theme.style_figure(fig, 340), use_container_width=True)
    st.caption(
        f"Shaded bands: red ≤ {RED_MAX_RUL}, amber {RED_MAX_RUL + 1}-{AMBER_MAX_RUL}, "
        f"green > {AMBER_MAX_RUL} cycles. Flag = fails within {RISK_HORIZON_CYCLES} cycles."
    )
    st.markdown("#### Engines, most urgent first")
    shown = st.multiselect(
        "Status filter",
        list(STATUS_LABEL.values()),
        default=list(STATUS_LABEL.values()),
        label_visibility="collapsed",
    )
    view = fleet[fleet["status"].map(STATUS_LABEL).isin(shown)]
    table = pd.DataFrame(
        {
            "Engine": view["unit_id"],
            "Status": [theme.chip_html(s, STATUS_LABEL[s]) for s in view["status"]],
            "Cycle": view["cycle"],
            "Predicted RUL": view["predicted_rul"].round(1),
            "True RUL": view["true_rul"].round(0),
            "Abs. error": view["abs_error"].round(1),
            "Failure risk": (view["risk_score"] * 100).round(0).astype(int).astype(str) + "%",
            f"Fails ≤{RISK_HORIZON_CYCLES}": ["yes" if a else "no" for a in view["at_risk"]],
        }
    )
    st.markdown(_html_table(table), unsafe_allow_html=True)


def tab_engine(subset: str) -> None:
    fleet = cached_fleet(subset)
    unit = st.selectbox("Engine", fleet["unit_id"].tolist(), key="engine_unit")
    row = fleet[fleet["unit_id"] == unit].iloc[0]
    pred = float(row["predicted_rul"])
    status = rul_status(pred)
    left, right = st.columns([1, 2])
    with left:
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=pred,
                number={"suffix": " cycles", "font": {"color": theme.STATUS_COLOR[status]}},
                title={"text": f"Engine {int(unit)}: predicted RUL"},
                gauge={
                    "axis": {"range": [0, RUL_CAP], "tickcolor": theme.MUTED},
                    "bar": {"color": theme.STATUS_COLOR[status], "thickness": 0.3},
                    "bgcolor": theme.PANEL,
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, RED_MAX_RUL], "color": "#4a1d24"},
                        {"range": [RED_MAX_RUL, AMBER_MAX_RUL], "color": "#4a3510"},
                        {"range": [AMBER_MAX_RUL, RUL_CAP], "color": "#123a2a"},
                    ],
                },
            )
        )
        st.plotly_chart(theme.style_figure(gauge, 320), use_container_width=True)
        st.markdown(
            theme.chip_html(status, STATUS_LABEL[status])
            + f' <span class="jh-note">true RUL {row["true_rul"]:.0f} · '
            f"abs. error {row['abs_error']:.1f} · "
            f"failure risk {row['risk_score'] * 100:.0f}%</span>",
            unsafe_allow_html=True,
        )
    trend = cached_trend(subset, int(unit))
    last_cycle = int(trend["cycle"].max())
    trend = trend.assign(
        true_rul=(float(row["true_rul"]) + (last_cycle - trend["cycle"])).clip(upper=RUL_CAP)
    )
    fig = go.Figure()
    _bands(fig, "y", RUL_CAP)
    fig.add_trace(
        go.Scatter(
            x=trend["cycle"],
            y=trend["true_rul"],
            name="True RUL (capped)",
            line={"color": theme.MUTED, "dash": "dot", "width": 2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=trend["cycle"],
            y=trend["predicted_rul"],
            name="Predicted RUL",
            line={"color": theme.AMBER, "width": 3},
            hovertemplate="cycle %{x}<br>predicted %{y:.1f}<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis_title="Cycle",
        yaxis_title="RUL (cycles)",
        hovermode="x unified",
        yaxis_range=[0, RUL_CAP + 5],
        title="RUL trend over the observed life",
    )
    with right:
        st.plotly_chart(theme.style_figure(fig, 400), use_container_width=True)
    st.caption(
        "True RUL is the official label counted back from the final observed cycle, "
        f"capped at {RUL_CAP} like the training target."
    )


def tab_models() -> None:
    if not RESULTS_MD.exists():
        st.warning(f"{RESULTS_MD} not found. Run `make evaluate` first.")
        return
    df = load_model_comparison(RESULTS_MD)
    metric = st.radio("Metric", list(METRICS), format_func=METRICS.get, horizontal=True)
    models = list(dict.fromkeys(df["model"]))
    fig = go.Figure()
    best = df.loc[df.groupby("subset")[metric].idxmin()]
    for subset in sorted(df["subset"].unique()):
        d = df[df["subset"] == subset].set_index("model").reindex(models)
        is_best = [m == best.loc[best["subset"] == subset, "model"].iloc[0] for m in models]
        fig.add_trace(
            go.Bar(
                x=models,
                y=d[metric],
                name=subset,
                marker_color=theme.SUBSET_COLOR[subset],
                marker_line={
                    "color": ["#FFFFFF" if b else theme.NAVY for b in is_best],
                    "width": [3 if b else 0.5 for b in is_best],
                },
                text=["★" if b else "" for b in is_best],
                textposition="outside",
                hovertemplate=f"{subset} %{{x}}<br>{metric} %{{y:.2f}}<extra></extra>",
            )
        )
    fig.update_layout(barmode="group", yaxis_title=METRICS[metric], xaxis_title="Model")
    if metric == "test_nasa_score":
        fig.update_yaxes(type="log")
    st.plotly_chart(theme.style_figure(fig, 420), use_container_width=True)
    winners = " · ".join(
        f"<b>{r.subset}</b>: {r.model} ({getattr(r, metric):.2f})" for r in best.itertuples()
    )
    st.markdown(
        f'<div class="jh-note">★ best per subset (white outline): {winners}. '
        "Bars are grouped per model, one colour per subset, never summed.</div>",
        unsafe_allow_html=True,
    )
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.caption("Source: reports/results_p2.md (official last-cycle test evaluation).")


def tab_drift() -> None:
    if not DRIFT_MD.exists():
        st.warning(f"{DRIFT_MD} not found. Run `make drift` first.")
        return
    report = parse_drift(DRIFT_MD.read_text(encoding="utf-8"))
    st.markdown(
        '<div class="jh-note">Two-sample Kolmogorov-Smirnov test per sensor, official '
        "train vs test rows. Test engines are truncated before failure, so some shift "
        "is expected by construction.</div>",
        unsafe_allow_html=True,
    )
    _kpis(
        [
            (
                s,
                v["summary"].split(" features")[0].replace(" of ", " / "),
                "red"
                if v["table"]["drifted"].sum() > 8
                else "amber"
                if v["table"]["drifted"].any()
                else "green",
                "features drifted",
            )
            for s, v in report.items()
        ]
    )
    subset = st.selectbox("Drift detail", list(report), key="drift_subset")
    table = report[subset]["table"].sort_values("KS stat")
    fig = go.Figure(
        go.Bar(
            x=table["KS stat"],
            y=table["feature"],
            orientation="h",
            marker_color=[theme.AMBER if d else theme.MUTED for d in table["drifted"]],
            hovertemplate="%{y}<br>KS %{x:.3f}<extra></extra>",
        )
    )
    fig.add_vline(
        x=0.1, line={"color": theme.RED, "dash": "dash"}, annotation_text="effect-size floor 0.1"
    )
    fig.update_layout(xaxis_title="KS statistic", title=f"{subset}: amber = drifted")
    st.plotly_chart(theme.style_figure(fig, 560), use_container_width=True)
    with st.expander("Full table"):
        st.dataframe(report[subset]["table"], use_container_width=True, hide_index=True)


def tab_cost() -> None:
    try:
        df = load_policy_costs(P3_MD, demo_dir() / "p3_policy.json")
    except (FileNotFoundError, ValueError) as exc:
        st.warning(f"Maintenance cost data unavailable: {exc}")
        return
    a = df.attrs["assumptions"]
    st.markdown(
        '<div class="jh-note"><b>Assumed costs, not real figures</b> (C-MAPSS contains no money): '
        f"planned maintenance €{a['planned_maintenance_eur']:,}, unplanned in-service failure "
        f"€{a['unplanned_failure_eur']:,}, forfeited life €{a['lost_life_eur_per_cycle']:,} per "
        "cycle. Policies are simulated on training engines with out-of-fold scores.</div>",
        unsafe_allow_html=True,
    )
    subsets = sorted(df["subset"].unique())
    fig = go.Figure()
    colors = {"run_to_failure": theme.RED, "fixed_best": "#4FC3F7", "model_driven": theme.AMBER}
    for key, label in POLICY_LABELS.items():
        d = df[df["policy"] == key].set_index("subset").reindex(subsets)
        fig.add_trace(
            go.Bar(
                x=subsets,
                y=d["eur_per_engine"],
                name=label,
                marker_color=colors[key],
                text=[f"€{v:,.0f}" for v in d["eur_per_engine"]],
                textposition="outside",
                hovertemplate=f"{label}<br>%{{x}}: €%{{y:,.0f}} per engine (assumed costs)"
                "<extra></extra>",
            )
        )
    fig.update_layout(
        barmode="group",
        yaxis_title="Assumed € per engine",
        xaxis_title="Subset",
        yaxis_range=[0, df["eur_per_engine"].max() * 1.15],
    )
    st.plotly_chart(theme.style_figure(fig, 420), use_container_width=True)
    pick = st.selectbox("Subset detail", subsets, key="cost_subset")
    d = df[df["subset"] == pick].set_index("policy")
    rtf, model, fixed = (
        d.loc[k, "eur_per_engine"] for k in ("run_to_failure", "model_driven", "fixed_best")
    )
    _kpis(
        [
            ("Model-driven", f"€{model:,.0f}", "green", "per engine, assumed"),
            ("Best fixed interval", f"€{fixed:,.0f}", "amber", "per engine, assumed"),
            ("Run-to-failure", f"€{rtf:,.0f}", "red", "per engine, assumed"),
            ("Saving vs fixed", f"€{fixed - model:,.0f}", "green", "model-driven, assumed"),
        ]
    )
    show = (
        d.rename(index=POLICY_LABELS)
        .reset_index()
        .rename(
            columns={
                "policy": "Policy",
                "eur_per_engine": "€ per engine (assumed)",
                "unplanned_rate": "Unplanned failure rate",
                "lost_life_cycles": "Mean lost life (cycles)",
            }
        )
    )
    st.dataframe(show.drop(columns="subset"), use_container_width=True, hide_index=True)
    st.caption(
        "Source: reports/results_p3.md section 5.1. Every euro figure is a function of the "
        "three assumed costs above and of simulated engines."
    )


def main() -> None:
    st.set_page_config(
        page_title="Jet Engine Health Monitor",
        page_icon="✈️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(theme.CSS, unsafe_allow_html=True)
    reg = get_registry()
    subsets = reg.available_subsets()
    st.markdown(theme.header_html(is_demo(reg.models_dir)), unsafe_allow_html=True)
    ready = bool(subsets) and RAW_DIR.exists()
    subset = None
    if ready:
        c1, c2 = st.columns([1, 4])
        subset = c1.selectbox("Subset", subsets, key="subset")
        c2.markdown(
            '<div class="jh-note" style="padding-top:1.9rem">Subset applies to the Fleet and '
            "Engine tabs. FD001-FD004 differ in operating conditions and fault modes.</div>",
            unsafe_allow_html=True,
        )
    t_fleet, t_engine, t_models, t_drift, t_cost = st.tabs(
        ["Fleet", "Engine", "Models", "Drift", "Maintenance cost"]
    )
    with t_fleet:
        if ready:
            tab_fleet(subset)
        else:
            st.error(
                "No trained models or raw data found. Run `make data train`, or restore "
                "`demo_artifacts/` to use the bundled demo."
            )
    with t_engine:
        if ready:
            tab_engine(subset)
    with t_models:
        tab_models()
    with t_drift:
        tab_drift()
    with t_cost:
        tab_cost()


main()
