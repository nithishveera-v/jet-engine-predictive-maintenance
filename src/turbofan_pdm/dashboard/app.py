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
    "test_rmse": "Test RMSE (cycles)",
    "test_nasa_score": "Test NASA score",
    "cv_rmse": "Cross-validated RMSE (cycles)",
}
MODEL_LABEL = {
    "naive_mean": "Naive mean",
    "lasso": "Lasso",
    "ridge": "Ridge",
    "random_forest": "Random forest",
    "hist_gbr": "Gradient boosting",
    "gru_rnn": "GRU network",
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


def _html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def _dot_label(status: str, text: str) -> str:
    return f"{theme.dot_html(status)}{text}"


def _threshold(fig: go.Figure, value: float, text: str, axis: str = "x") -> None:
    line = {"color": theme.FAINT, "dash": "dot", "width": 1}
    kw = {"annotation_text": text, "annotation_font": {"size": 11, "color": theme.MUTED}}
    if axis == "x":
        fig.add_vline(x=value, line=line, annotation_position="top", **kw)
    else:
        fig.add_hline(y=value, line=line, annotation_position="top left", **kw)


def tab_fleet(subset: str) -> None:
    fleet = cached_fleet(subset)
    loaded = get_registry().get(subset)
    fleet = fleet.assign(status=fleet["predicted_rul"].map(rul_status))
    n = {s: int((fleet["status"] == s).sum()) for s in STATUS_LABEL}
    _html(
        f'<div class="jh-note">{subset} official test engines, last observed cycle. '
        f"RUL model <b>{MODEL_LABEL.get(loaded.model_name, loaded.model_name)}</b> "
        f"(best by cross-validation). {RISK_HORIZON_CYCLES}-cycle failure flag from "
        f"<b>{fleet.attrs.get('risk_model')}</b>.</div>"
    )
    _html(
        theme.stats_html(
            [
                ("Engines", str(len(fleet)), "", "in the test fleet"),
                (_dot_label("red", "Critical"), str(n["red"]), "", f"RUL ≤ {RED_MAX_RUL}"),
                (
                    _dot_label("amber", "Watch"),
                    str(n["amber"]),
                    "",
                    f"RUL {RED_MAX_RUL + 1}–{AMBER_MAX_RUL}",
                ),
                (_dot_label("green", "Healthy"), str(n["green"]), "", f"RUL > {AMBER_MAX_RUL}"),
                (
                    "Mean absolute error",
                    f"{fleet['abs_error'].mean():.1f}",
                    "cycles",
                    "predicted vs official RUL",
                ),
            ]
        )
    )
    left, right = st.columns([7, 5], gap="large")
    with left:
        st.markdown("#### Engines")
        options = {f"All {len(fleet)}": None} | {
            f"{label} {n[key]}": key for key, label in STATUS_LABEL.items()
        }
        shown = st.radio(
            "Status", list(options), horizontal=True, label_visibility="collapsed", key="status"
        )
        want = options.get(shown)
        view = fleet if want is None else fleet[fleet["status"] == want]
        table = pd.DataFrame(
            {
                "Engine": view["unit_id"].astype(int),
                "Status": ["●  " + STATUS_LABEL[s] for s in view["status"]],
                "Cycle": view["cycle"].astype(int),
                "Predicted RUL": view["predicted_rul"].round(1),
                "True RUL": view["true_rul"].round(0).astype(int),
                "Abs. error": view["abs_error"].round(1),
                "Failure risk": (view["risk_score"] * 100).round(0),
            }
        )
        colors = {f"●  {v}": theme.STATUS_COLOR[k] for k, v in STATUS_LABEL.items()}
        styled = table.style.format(
            {"Predicted RUL": "{:.1f}", "Abs. error": "{:.1f}", "Failure risk": "{:.0f}%"}
        ).map(lambda v: f"color: {colors.get(v, theme.TEXT)}", subset=["Status"])
        st.dataframe(
            styled,
            hide_index=True,
            use_container_width=True,
            height=470,
            column_config={
                "Engine": st.column_config.NumberColumn(width="small"),
                "Status": st.column_config.TextColumn(width="small"),
                "Failure risk": st.column_config.NumberColumn(
                    help=f"Classifier probability of failure within {RISK_HORIZON_CYCLES} cycles"
                ),
            },
        )
        st.caption("Sorted by predicted RUL, most urgent first. Click a header to re-sort.")
    with right:
        st.markdown("#### Predicted RUL distribution")
        fig = go.Figure(
            go.Histogram(
                x=fleet["predicted_rul"],
                xbins={"start": 0, "end": RUL_CAP + 5, "size": 5},
                marker={"color": "#C9CDD3", "line": {"color": theme.BG, "width": 1}},
                hovertemplate="%{x} cycles<br>%{y} engines<extra></extra>",
            )
        )
        _threshold(fig, RED_MAX_RUL, f"{RED_MAX_RUL}")
        _threshold(fig, AMBER_MAX_RUL, f"{AMBER_MAX_RUL}")
        fig.update_layout(xaxis_title="Predicted RUL (cycles)", yaxis_title="Engines")
        st.plotly_chart(
            theme.style_figure(fig, 470).update_layout(bargap=0.08), use_container_width=True
        )
        st.caption(
            f"Dotted lines mark the Critical (≤ {RED_MAX_RUL}) and Watch (≤ {AMBER_MAX_RUL}) bands."
        )


def tab_engine(subset: str) -> None:
    fleet = cached_fleet(subset)
    c, _ = st.columns([1, 5])
    unit = c.selectbox("Engine", fleet["unit_id"].tolist(), key="engine_unit")
    row = fleet[fleet["unit_id"] == unit].iloc[0]
    pred = float(row["predicted_rul"])
    status = rul_status(pred)
    left, right = st.columns([1, 2.4], gap="large")
    with left:
        flag = "Yes" if row["at_risk"] else "No"
        _html(
            f'<div class="jh-label" style="margin-top:24px">Predicted RUL · engine {int(unit)}'
            f'</div><div class="jh-big">{pred:.1f}<small>cycles</small></div>'
            f'<div class="jh-note" style="margin-top:8px;display:flex;align-items:center;gap:6px">'
            f"{theme.dot_html(status)}{STATUS_LABEL[status]}</div>"
            + theme.bullet_html(pred, RED_MAX_RUL, AMBER_MAX_RUL, RUL_CAP)
            + '<table class="jh-kv">'
            f"<tr><td>True RUL (official)</td><td>{row['true_rul']:.0f} cycles</td></tr>"
            f"<tr><td>Absolute error</td><td>{row['abs_error']:.1f} cycles</td></tr>"
            f"<tr><td>Failure risk, {RISK_HORIZON_CYCLES} cycles</td>"
            f"<td>{row['risk_score'] * 100:.0f}%</td></tr>"
            f"<tr><td>Flagged for maintenance</td><td>{flag}</td></tr>"
            f"<tr><td>Last observed cycle</td><td>{int(row['cycle'])}</td></tr></table>"
        )
    trend = cached_trend(subset, int(unit))
    last_cycle = int(trend["cycle"].max())
    trend = trend.assign(
        true_rul=(float(row["true_rul"]) + (last_cycle - trend["cycle"])).clip(upper=RUL_CAP)
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=trend["cycle"],
            y=trend["true_rul"],
            name="True RUL (capped at 125)",
            line={"color": theme.FAINT, "dash": "dot", "width": 1.5},
            hovertemplate="%{y:.0f} cycles<extra>True RUL</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=trend["cycle"],
            y=trend["predicted_rul"],
            name="Predicted RUL",
            line={"color": theme.ACCENT, "width": 2},
            hovertemplate="%{y:.1f} cycles<extra>Predicted</extra>",
        )
    )
    fig.add_hline(
        y=RED_MAX_RUL,
        line={"color": theme.RED, "dash": "dash", "width": 1},
        annotation_text=f"{RED_MAX_RUL}-cycle threshold",
        annotation_position="top left",
        annotation_font={"size": 11, "color": theme.RED},
    )
    fig.update_layout(
        xaxis_title="Cycle",
        yaxis_title="RUL (cycles)",
        hovermode="x unified",
        yaxis_range=[0, RUL_CAP + 5],
    )
    with right:
        st.markdown("#### RUL over the observed life")
        st.plotly_chart(theme.style_figure(fig, 400), use_container_width=True)
        st.caption(
            "True RUL is the official label counted back from the last observed cycle, "
            f"capped at {RUL_CAP} like the training target."
        )


def tab_models() -> None:
    if not RESULTS_MD.exists():
        st.warning(f"{RESULTS_MD} not found. Run `make evaluate` first.")
        return
    df = load_model_comparison(RESULTS_MD)
    metric = st.radio(
        "Metric", list(METRICS), format_func=METRICS.get, horizontal=True, key="metric"
    )
    models = list(dict.fromkeys(df["model"]))
    labels = [MODEL_LABEL.get(m, m) for m in models]
    best = df.loc[df.groupby("subset")[metric].idxmin()].set_index("subset")["model"]
    fig = go.Figure()
    for subset in sorted(df["subset"].unique()):
        d = df[df["subset"] == subset].set_index("model").reindex(models)
        is_best = [m == best[subset] for m in models]
        fmt = "{:,.0f}" if metric == "test_nasa_score" else "{:.1f}"
        fig.add_trace(
            go.Bar(
                x=labels,
                y=d[metric],
                name=subset,
                marker_color=[theme.ACCENT if b else theme.SUBSET_COLOR[subset] for b in is_best],
                text=[fmt.format(v) if b else "" for v, b in zip(d[metric], is_best, strict=True)],
                textposition="outside",
                textfont={"size": 10, "color": theme.ACCENT},
                cliponaxis=False,
                hovertemplate=f"{subset} · %{{x}}<br>{METRICS[metric]}: %{{y:,.2f}}<extra></extra>",
            )
        )
    fig.update_layout(barmode="group", yaxis_title=METRICS[metric], bargroupgap=0.08)
    if metric == "test_nasa_score":
        fig.update_yaxes(type="log")
    st.markdown("#### Model comparison, lower is better")
    st.plotly_chart(theme.style_figure(fig, 420), use_container_width=True)
    winners = " · ".join(f"{s} <b>{MODEL_LABEL.get(m, m)}</b>" for s, m in best.items())
    _html(
        '<div class="jh-note">Grey shades are subsets FD001 (lightest) to FD004 (darkest); '
        f"the blue bar is the best model of that subset. Best: {winners}.</div>"
    )
    st.markdown("#### All results")
    show = df.assign(
        model=df["model"].map(lambda m: MODEL_LABEL.get(m, m)),
        cv_selected=df["cv_selected"].map({True: "Yes", False: ""}),
    )
    st.dataframe(
        show,
        use_container_width=True,
        hide_index=True,
        column_config={
            "subset": "Subset",
            "model": "Model",
            "cv_rmse": st.column_config.NumberColumn("CV RMSE", format="%.2f"),
            "test_rmse": st.column_config.NumberColumn("Test RMSE", format="%.2f"),
            "test_mae": st.column_config.NumberColumn("Test MAE", format="%.2f"),
            "test_nasa_score": st.column_config.NumberColumn("NASA score", format="%.0f"),
            "test_rmse_uncapped": st.column_config.NumberColumn(
                "Test RMSE, uncapped", format="%.2f"
            ),
            "cv_selected": st.column_config.TextColumn("Selected by CV"),
        },
    )
    st.caption("Source: reports/results_p2.md, official last-cycle test evaluation.")


def tab_drift() -> None:
    if not DRIFT_MD.exists():
        st.warning(f"{DRIFT_MD} not found. Run `make drift` first.")
        return
    report = parse_drift(DRIFT_MD.read_text(encoding="utf-8"))
    _html(
        '<div class="jh-note">Two-sample Kolmogorov–Smirnov test per sensor, official train vs '
        "test rows. Test engines stop before failure, so some shift is expected by "
        "construction.</div>"
    )
    stats = []
    for s, v in report.items():
        t = v["table"]
        stats.append((s, str(int(t["drifted"].sum())), f"/ {len(t)}", "features drifted"))
    _html(theme.stats_html(stats))
    c, _ = st.columns([1, 5])
    subset = c.selectbox("Subset", list(report), key="drift_subset")
    table = report[subset]["table"].sort_values("KS stat")
    fig = go.Figure(
        go.Bar(
            x=table["KS stat"],
            y=table["feature"],
            orientation="h",
            marker_color=["#DDA15E" if d else "#D1D5DB" for d in table["drifted"]],
            hovertemplate="%{y}<br>KS statistic %{x:.3f}<extra></extra>",
        )
    )
    _threshold(fig, 0.1, "effect-size floor 0.1")
    fig.update_layout(xaxis_title="KS statistic", bargap=0.35)
    st.markdown(f"#### {subset}: KS statistic per feature")
    st.plotly_chart(theme.style_figure(fig, 560), use_container_width=True)
    st.caption("Amber bars are drifted features (Bonferroni-corrected p and KS ≥ 0.1).")
    with st.expander("Full table"):
        st.dataframe(report[subset]["table"], use_container_width=True, hide_index=True)


def tab_cost() -> None:
    try:
        df = load_policy_costs(P3_MD, demo_dir() / "p3_policy.json")
    except (FileNotFoundError, ValueError) as exc:
        st.warning(f"Maintenance cost data unavailable: {exc}")
        return
    a = df.attrs["assumptions"]
    _html(
        '<div class="jh-note"><b>All euro figures are assumptions</b>, not real costs '
        "(C-MAPSS contains no money): planned maintenance "
        f"€{a['planned_maintenance_eur']:,}, unplanned in-service failure "
        f"€{a['unplanned_failure_eur']:,}, forfeited life €{a['lost_life_eur_per_cycle']:,} "
        "per cycle. Policies are simulated on training engines with out-of-fold scores.</div>"
    )
    subsets = sorted(df["subset"].unique())
    fig = go.Figure()
    colors = {"run_to_failure": "#D1D5DB", "fixed_best": "#6B7280", "model_driven": theme.ACCENT}
    for key, label in POLICY_LABELS.items():
        d = df[df["policy"] == key].set_index("subset").reindex(subsets)
        fig.add_trace(
            go.Bar(
                x=subsets,
                y=d["eur_per_engine"],
                name=label,
                marker_color=colors[key],
                text=[f"€{v / 1000:,.0f}k" for v in d["eur_per_engine"]],
                textposition="outside",
                textfont={"size": 10, "color": theme.MUTED},
                cliponaxis=False,
                hovertemplate=f"{label} · %{{x}}<br>€%{{y:,.0f}} per engine (assumed)"
                "<extra></extra>",
            )
        )
    fig.update_layout(
        barmode="group",
        yaxis_title="Assumed cost per engine (€)",
        yaxis_tickprefix="€",
        yaxis_tickformat="~s",
        yaxis_range=[0, df["eur_per_engine"].max() * 1.12],
    )
    st.markdown("#### Cost per engine by maintenance policy")
    st.plotly_chart(theme.style_figure(fig, 400), use_container_width=True)
    c, _ = st.columns([1, 5])
    pick = c.selectbox("Subset", subsets, key="cost_subset")
    d = df[df["subset"] == pick].set_index("policy")
    rtf, model, fixed = (
        d.loc[k, "eur_per_engine"] for k in ("run_to_failure", "model_driven", "fixed_best")
    )
    _html(
        theme.stats_html(
            [
                ("Model-driven", f"€{model:,.0f}", "", "per engine, assumed"),
                ("Best fixed interval", f"€{fixed:,.0f}", "", "per engine, assumed"),
                ("Run-to-failure", f"€{rtf:,.0f}", "", "per engine, assumed"),
                ("Saving vs fixed interval", f"€{fixed - model:,.0f}", "", "per engine, assumed"),
            ]
        )
    )
    show = d.rename(index=POLICY_LABELS).reset_index().drop(columns="subset")
    show["eur_per_engine"] = show["eur_per_engine"].map(lambda v: f"€{v:,.0f}")
    st.dataframe(
        show,
        use_container_width=True,
        hide_index=True,
        column_config={
            "policy": "Policy",
            "eur_per_engine": st.column_config.TextColumn("Cost per engine (assumed)"),
            "unplanned_rate": st.column_config.NumberColumn(
                "Unplanned failure rate", format="%.2f"
            ),
            "lost_life_cycles": st.column_config.NumberColumn(
                "Mean lost life (cycles)", format="%.1f"
            ),
        },
    )
    st.caption(
        "Source: reports/results_p3.md section 5.1. Every euro figure follows from the three "
        "assumed costs above and from simulated engines."
    )


def main() -> None:
    st.set_page_config(
        page_title="Jet Engine Health Monitor", layout="wide", initial_sidebar_state="collapsed"
    )
    _html(theme.CSS)
    reg = get_registry()
    subsets = reg.available_subsets()
    _html(theme.header_html(is_demo(reg.models_dir)))
    ready = bool(subsets) and RAW_DIR.exists()
    subset = None
    if ready:
        c0, c1, c2 = st.columns([0.7, 1.1, 7], vertical_alignment="center")
        c0.markdown('<div class="jh-note">Fleet subset</div>', unsafe_allow_html=True)
        subset = c1.selectbox("Fleet subset", subsets, key="subset", label_visibility="collapsed")
        c2.markdown(
            '<div class="jh-note">Applies to Fleet and Engine. FD001–FD004 differ in '
            "operating conditions and fault modes.</div>",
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
