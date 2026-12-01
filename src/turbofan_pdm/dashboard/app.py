"""Jet Engine Health Monitor: Streamlit dashboard (fleet, engine, models, drift, cost).

Run with ``make dashboard`` (``streamlit run src/turbofan_pdm/dashboard/app.py``).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from turbofan_pdm.api.service import RISK_HORIZON_CYCLES, ModelRegistry
from turbofan_pdm.dashboard import theme
from turbofan_pdm.dashboard.data import (
    AMBER_MAX_RUL,
    POLICY_LABELS,
    RED_MAX_RUL,
    engine_sensors,
    engine_trend,
    eur,
    fleet_overview,
    load_model_comparison,
    load_policy_costs,
    parse_drift,
    risk_label,
    rul_status,
)
from turbofan_pdm.demo import demo_dir, is_demo, resolve_raw_dir

RAW_DIR = resolve_raw_dir()
RESULTS_MD = Path(os.environ.get("TURBOFAN_RESULTS_MD", "reports/results_p2.md"))
P3_MD = Path(os.environ.get("TURBOFAN_P3_MD", "reports/results_p3.md"))
DRIFT_MD = Path(os.environ.get("TURBOFAN_DRIFT_MD", "reports/drift.md"))
RUL_CAP = 125
TABLE_ROW = 30  # px per fleet-table row; the table shows 15 rows, then scrolls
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


@st.cache_data(show_spinner=False)
def cached_sensors(subset: str, unit_id: int) -> pd.DataFrame:
    return engine_sensors(RAW_DIR, subset, unit_id)


def _html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def _section(title: str, note: str = "") -> None:
    _html(theme.section_html(title, note))


def _chart(fig: go.Figure, pal: theme.Palette, height: int, **layout) -> None:
    # theme=None: Streamlit's own Plotly theme would override the Inter font and the palette.
    st.plotly_chart(
        theme.style_figure(fig, pal, height).update_layout(**layout),
        use_container_width=True,
        theme=None,
        config={"displayModeBar": False},
    )


def _segmented(label: str, options: list, key: str, **kw):
    """Horizontal radio styled as a flat segmented control (see theme.css)."""
    return st.radio(label, options, key=key, horizontal=True, label_visibility="collapsed", **kw)


def _dot_label(pal: theme.Palette, status: str, text: str) -> str:
    return f"{theme.dot_html(pal, status)}{text}"


def _threshold(
    fig: go.Figure, pal: theme.Palette, value: float, text: str, axis: str = "x"
) -> None:
    line = {"color": pal.faint, "dash": "dot", "width": 1}
    kw = {"annotation_text": text, "annotation_font": {"size": 11, "color": pal.faint}}
    if axis == "x":
        fig.add_vline(x=value, line=line, annotation_position="top", **kw)
    else:
        fig.add_hline(y=value, line=line, annotation_position="top left", **kw)


def tab_fleet(subset: str, pal: theme.Palette) -> None:
    fleet = cached_fleet(subset)
    loaded = get_registry().get(subset)
    fleet = fleet.assign(status=fleet["predicted_rul"].map(rul_status))
    n = {s: int((fleet["status"] == s).sum()) for s in STATUS_LABEL}
    _html(
        theme.stats_html(
            [
                ("Engines", str(len(fleet)), "", f"{subset} test fleet, last observed cycle"),
                (_dot_label(pal, "red", "Critical"), str(n["red"]), "", f"RUL ≤ {RED_MAX_RUL}"),
                (
                    _dot_label(pal, "amber", "Watch"),
                    str(n["amber"]),
                    "",
                    f"RUL {RED_MAX_RUL + 1}–{AMBER_MAX_RUL}",
                ),
                (
                    _dot_label(pal, "green", "Healthy"),
                    str(n["green"]),
                    "",
                    f"RUL > {AMBER_MAX_RUL}",
                ),
                (
                    "Mean absolute error",
                    f"{fleet['abs_error'].mean():.1f}",
                    "cycles",
                    "predicted vs official RUL",
                ),
            ]
        )
    )
    left, right = st.columns([7, 4], gap="large")
    with left:
        _section(
            "Engines",
            f"RUL model {MODEL_LABEL.get(loaded.model_name, loaded.model_name)} · "
            f"risk model {fleet.attrs.get('risk_model', '').replace('_', ' ')}",
        )
        options = {f"All {len(fleet)}": None} | {
            f"{label} {n[key]}": key for key, label in STATUS_LABEL.items()
        }
        want = options[_segmented("Status", list(options), key="status")]
        view = fleet if want is None else fleet[fleet["status"] == want]
        table = pd.DataFrame(
            {
                "Engine": view["unit_id"].astype(int),
                "Status": ["●  " + STATUS_LABEL[s] for s in view["status"]],
                "Cycle": view["cycle"].astype(int),
                "Predicted RUL": view["predicted_rul"].round(0).astype(int),
                "True RUL": view["true_rul"].round(0).astype(int),
                "Abs. error": view["abs_error"].round(1),
                "Failure risk": [risk_label(p) for p in view["risk_score"]],
                "Risk bar": view["risk_score"].astype(float),
            }
        )
        colors = {f"●  {v}": pal.status[k] for k, v in STATUS_LABEL.items()}
        styled = table.style.format({"Abs. error": "{:.1f}"}).map(
            lambda v: f"color: {colors.get(v, pal.text)}", subset=["Status"]
        )
        st.dataframe(
            styled,
            hide_index=True,
            use_container_width=True,
            height=TABLE_ROW * 15 + TABLE_ROW + 3,
            row_height=TABLE_ROW,
            column_config={
                "Engine": st.column_config.NumberColumn(width="small"),
                "Status": st.column_config.TextColumn(width="small"),
                "Cycle": st.column_config.NumberColumn(width="small"),
                "Predicted RUL": st.column_config.NumberColumn(format="%d cycles"),
                "True RUL": st.column_config.NumberColumn(format="%d"),
                "Failure risk": st.column_config.TextColumn(
                    width="small",
                    help=f"Classifier probability of failure within {RISK_HORIZON_CYCLES} "
                    "cycles, as a percentage. Values of 99.5% and above show as >99%.",
                ),
                "Risk bar": st.column_config.ProgressColumn(
                    "",
                    format=" ",
                    min_value=0.0,
                    max_value=1.0,
                    width="small",
                ),
            },
        )
        _html(
            f'<div class="jh-note" style="font-size:12px">The {RISK_HORIZON_CYCLES}-cycle '
            "failure classifier is near-certain (>99%) for engines already inside the critical "
            "band, so risk separates engines best in the watch band. Most urgent first; click "
            "a header to re-sort.</div>"
        )
    with right:
        _section("Predicted RUL distribution", f"{len(fleet)} engines, 5-cycle bins")
        rul = fleet["predicted_rul"].clip(lower=0, upper=RUL_CAP)
        bins = (np.ceil(rul / 5).clip(lower=1) - 1).astype(int)  # (0,5], (5,10], …
        counts = bins.value_counts().reindex(range(RUL_CAP // 5), fill_value=0)
        lefts = counts.index.to_numpy() * 5
        bands = [rul_status(x + 5) for x in lefts]
        fig = go.Figure(
            go.Bar(
                x=lefts + 2.5,
                y=counts.to_numpy(),
                width=5 * 0.92,
                marker={"color": [pal.status_fill[b] for b in bands], "line": {"width": 0}},
                customdata=np.stack([lefts, lefts + 5], axis=1),
                hovertemplate="%{customdata[0]}–%{customdata[1]} cycles<br>%{y} engines"
                "<extra></extra>",
            )
        )
        _threshold(fig, pal, RED_MAX_RUL, f"Critical ≤ {RED_MAX_RUL}")
        _threshold(fig, pal, AMBER_MAX_RUL, f"Watch ≤ {AMBER_MAX_RUL}")
        fig.update_layout(
            xaxis_title="Predicted RUL (cycles)",
            yaxis_title="Engines",
            xaxis_range=[0, RUL_CAP],
            showlegend=False,
        )
        _chart(fig, pal, TABLE_ROW * 16 + 46)


def tab_engine(subset: str, pal: theme.Palette) -> None:
    fleet = cached_fleet(subset)
    left, right = st.columns([1, 2.6], gap="large")
    with left:
        _section("Engine")
        unit = st.selectbox(
            "Engine", fleet["unit_id"].tolist(), key="engine_unit", label_visibility="collapsed"
        )
    row = fleet[fleet["unit_id"] == unit].iloc[0]
    pred = float(row["predicted_rul"])
    status = rul_status(pred)
    with left:
        flag = "Yes" if row["at_risk"] else "No"
        _html(
            f'<div class="jh-label" style="margin-top:12px">Predicted RUL</div>'
            f'<div class="jh-big">{pred:.0f}<small>cycles</small></div>'
            f'<div class="jh-note" style="margin-top:6px;display:flex;align-items:center;gap:6px">'
            f"{theme.dot_html(pal, status)}{STATUS_LABEL[status]}</div>"
            + theme.bullet_html(pal, pred, RED_MAX_RUL, AMBER_MAX_RUL, RUL_CAP)
            + '<table class="jh-kv">'
            f"<tr><td>True RUL (official)</td><td>{row['true_rul']:.0f} cycles</td></tr>"
            f"<tr><td>Absolute error</td><td>{row['abs_error']:.1f} cycles</td></tr>"
            f"<tr><td>Failure risk, {RISK_HORIZON_CYCLES} cycles</td>"
            f"<td>{risk_label(float(row['risk_score']))}</td></tr>"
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
            name=f"True RUL (capped at {RUL_CAP})",
            line={"color": pal.faint, "dash": "dot", "width": 1.5},
            hovertemplate="%{y:.0f} cycles<extra>True RUL</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=trend["cycle"],
            y=trend["predicted_rul"],
            name="Predicted RUL",
            line={"color": pal.accent, "width": 2},
            hovertemplate="%{y:.1f} cycles<extra>Predicted</extra>",
        )
    )
    _threshold(fig, pal, RED_MAX_RUL, f"Critical ≤ {RED_MAX_RUL}", axis="y")
    fig.update_layout(
        xaxis_title="Cycle",
        yaxis_title="RUL (cycles)",
        hovermode="x unified",
        yaxis_range=[0, RUL_CAP + 5],
    )
    with right:
        _section(f"Engine {int(unit)}: RUL over the observed life")
        _chart(fig, pal, 372)
    sensors = cached_sensors(subset, int(unit))
    labels = list(dict.fromkeys(sensors["label"]))
    _section(
        "Most trending sensors",
        "standardised within operating regime, 10-cycle rolling mean",
    )
    sfig = make_subplots(rows=1, cols=len(labels), subplot_titles=labels, horizontal_spacing=0.04)
    for i, lab in enumerate(labels, start=1):
        d = sensors[sensors["label"] == lab]
        sfig.add_trace(
            go.Scatter(
                x=d["cycle"],
                y=d["z"],
                mode="lines",
                line={"color": pal.text, "width": 1.5},
                showlegend=False,
                hovertemplate=f"{lab}<br>cycle %{{x}}: %{{y:.2f}} σ<extra></extra>",
            ),
            row=1,
            col=i,
        )
    for i, ann in enumerate(sfig.layout.annotations):
        ann.update(
            x=sfig.layout[f"xaxis{i + 1 if i else ''}"].domain[0],
            xanchor="left",
            font={"size": 12, "color": pal.muted},
        )
    sfig.update_yaxes(nticks=4)
    sfig.update_xaxes(nticks=5)
    _chart(sfig, pal, 190, margin={"l": 8, "r": 8, "t": 30, "b": 8})


def tab_models(pal: theme.Palette) -> None:
    if not RESULTS_MD.exists():
        st.warning(f"{RESULTS_MD} not found. Run `make evaluate` first.")
        return
    df = load_model_comparison(RESULTS_MD)
    _section("Model comparison", "lower is better · best per subset outlined and labelled")
    metric = _segmented("Metric", list(METRICS), key="metric", format_func=METRICS.get)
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
                marker={
                    "color": pal.subset[subset],
                    "line": {
                        "color": [pal.text if b else pal.subset[subset] for b in is_best],
                        "width": [1.5 if b else 0 for b in is_best],
                    },
                },
                text=[fmt.format(v) if b else "" for v, b in zip(d[metric], is_best, strict=True)],
                textposition="outside",
                textfont={"family": theme.FONT, "size": 11, "color": pal.text},
                cliponaxis=False,
                hovertemplate=f"{subset} · %{{x}}<br>{METRICS[metric]}: %{{y:,.2f}}<extra></extra>",
            )
        )
    fig.update_layout(barmode="group", yaxis_title=METRICS[metric], bargap=0.22, bargroupgap=0.06)
    fig.update_xaxes(showgrid=False)
    if metric == "test_nasa_score":
        fig.update_yaxes(type="log")
    _chart(fig, pal, 400)
    winners = " · ".join(f"{s} <b>{MODEL_LABEL.get(m, m)}</b>" for s, m in best.items())
    _html(f'<div class="jh-note">Best by {METRICS[metric].split(" (")[0]}: {winners}.</div>')
    _section("All results")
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


def tab_drift(pal: theme.Palette) -> None:
    if not DRIFT_MD.exists():
        st.warning(f"{DRIFT_MD} not found. Run `make drift` first.")
        return
    report = parse_drift(DRIFT_MD.read_text(encoding="utf-8"))
    stats = []
    for s, v in report.items():
        t = v["table"]
        stats.append((s, str(int(t["drifted"].sum())), f"/ {len(t)}", "features drifted"))
    _html(theme.stats_html(stats))
    _section(
        "KS statistic per feature",
        "two-sample Kolmogorov–Smirnov, official train vs test rows; test engines stop "
        "before failure, so some shift is expected",
    )
    subset = _segmented("Subset", list(report), key="drift_subset")
    table = report[subset]["table"].sort_values("KS stat")
    fig = go.Figure(
        go.Bar(
            x=table["KS stat"],
            y=table["feature"],
            orientation="h",
            marker_color=[
                pal.status_fill["amber"] if d else pal.neutral_fill for d in table["drifted"]
            ],
            hovertemplate="%{y}<br>KS statistic %{x:.3f}<extra></extra>",
        )
    )
    _threshold(fig, pal, 0.1, "effect-size floor 0.1")
    fig.update_layout(xaxis_title="KS statistic", bargap=0.35)
    fig.update_yaxes(showgrid=False)
    _chart(fig, pal, 520)
    st.caption("Amber bars are drifted features (Bonferroni-corrected p and KS ≥ 0.1).")
    with st.expander("Full table"):
        st.dataframe(report[subset]["table"], use_container_width=True, hide_index=True)


def tab_cost(pal: theme.Palette) -> None:
    try:
        df = load_policy_costs(P3_MD, demo_dir() / "p3_policy.json")
    except (FileNotFoundError, ValueError) as exc:
        st.warning(f"Maintenance cost data unavailable: {exc}")
        return
    a = df.attrs["assumptions"]
    _section("Cost per engine by maintenance policy", "assumed costs, simulated engines")
    _html(
        '<div class="jh-note"><b>All euro figures are assumptions</b>, not real costs '
        "(C-MAPSS contains no money): planned maintenance "
        f"{eur(a['planned_maintenance_eur'])}, unplanned in-service failure "
        f"{eur(a['unplanned_failure_eur'])}, forfeited life {eur(a['lost_life_eur_per_cycle'])} "
        "per cycle. Policies are simulated on training engines with out-of-fold scores.</div>"
    )
    subsets = sorted(df["subset"].unique())
    fig = go.Figure()
    colors = {
        "run_to_failure": pal.neutral_fill,
        "fixed_best": pal.neutral_mid,
        "model_driven": pal.accent,
    }
    for key, label in POLICY_LABELS.items():
        d = df[df["policy"] == key].set_index("subset").reindex(subsets)
        fig.add_trace(
            go.Bar(
                x=subsets,
                y=d["eur_per_engine"],
                name=label,
                marker_color=colors[key],
                text=[eur(v) for v in d["eur_per_engine"]],
                textposition="outside",
                textfont={"family": theme.FONT, "size": 11, "color": pal.muted},
                cliponaxis=False,
                hovertemplate=f"{label} · %{{x}}<br>€%{{y:,.0f}} per engine (assumed)"
                "<extra></extra>",
            )
        )
    fig.update_layout(
        barmode="group",
        yaxis_title="Assumed cost per engine (€)",
        yaxis_tickprefix="€",
        yaxis_tickformat=",.0f",
        yaxis_range=[0, df["eur_per_engine"].max() * 1.12],
    )
    fig.update_xaxes(showgrid=False)
    _chart(fig, pal, 360)
    _section("Subset detail")
    pick = _segmented("Subset", subsets, key="cost_subset")
    d = df[df["subset"] == pick].set_index("policy")
    rtf, model, fixed = (
        d.loc[k, "eur_per_engine"] for k in ("run_to_failure", "model_driven", "fixed_best")
    )
    _html(
        theme.stats_html(
            [
                ("Model-driven", eur(model), "", "per engine, assumed"),
                ("Best fixed interval", eur(fixed), "", "per engine, assumed"),
                ("Run-to-failure", eur(rtf), "", "per engine, assumed"),
                ("Saving vs fixed interval", eur(fixed - model), "", "per engine, assumed"),
            ]
        )
    )
    show = d.rename(index=POLICY_LABELS).reset_index().drop(columns="subset")
    show["eur_per_engine"] = show["eur_per_engine"].map(eur)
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
    pal = theme.active_palette()
    _html(theme.css(pal))
    reg = get_registry()
    subsets = reg.available_subsets()
    ready = bool(subsets) and RAW_DIR.exists()
    subset = None
    with st.container(key="appbar"):
        brand, label, pick = st.columns([10, 1.2, 1.1], vertical_alignment="center")
        brand.markdown(theme.brand_html(), unsafe_allow_html=True)
        if ready:
            label.markdown(theme.picker_label_html(is_demo(reg.models_dir)), unsafe_allow_html=True)
            subset = pick.selectbox(
                "Fleet subset", subsets, key="subset", label_visibility="collapsed"
            )
    t_fleet, t_engine, t_models, t_drift, t_cost = st.tabs(
        ["Fleet", "Engine", "Models", "Drift", "Maintenance cost"]
    )
    with t_fleet:
        if ready:
            tab_fleet(subset, pal)
        else:
            st.error(
                "No trained models or raw data found. Run `make data train`, or restore "
                "`demo_artifacts/` to use the bundled demo."
            )
    with t_engine:
        if ready:
            tab_engine(subset, pal)
    with t_models:
        tab_models(pal)
    with t_drift:
        tab_drift(pal)
    with t_cost:
        tab_cost(pal)


main()
