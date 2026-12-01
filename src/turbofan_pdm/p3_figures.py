"""Figures for the Phase P3 report."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import precision_recall_curve

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
MODEL_COLORS = {"logistic_regression": "#1f77b4", "svm_rbf": "#d62728", "random_forest": "#2ca02c"}


def _grid(subsets: list[str], **kw: Any) -> tuple[plt.Figure, np.ndarray]:
    n = len(subsets)
    cols = 2 if n > 1 else 1
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 4.2 * rows), squeeze=False, **kw)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    return fig, axes.ravel()


def plot_km(results: dict, out: Path) -> None:
    subs = results["subsets"]
    fig, axes = _grid(subs)
    for ax, s in zip(axes, subs, strict=False):
        r = results["survival"][s]
        r["km_train"].plot_survival_function(ax=ax, ci_show=True, color="#1f77b4")
        r["km_pooled"].plot_survival_function(ax=ax, ci_show=False, color="#ff7f0e", ls="--")
        r["km_oracle"].plot_survival_function(ax=ax, ci_show=False, color="#2ca02c", ls=":")
        ax.set(title=f"{s}: Kaplan-Meier", xlabel="cycles", ylabel="S(t)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_failure_probability(results: dict, out: Path) -> None:
    subs = results["subsets"]
    fig, axes = _grid(subs)
    for ax, s in zip(axes, subs, strict=False):
        r = results["survival"][s]
        r["failure_curve"].plot(ax=ax, color="black", lw=2, label="Kaplan-Meier F(t)")
        for col, style in zip(r["profiles"].columns, ["-.", "--", ":"], strict=False):
            ax.plot(r["profiles"].index, r["profiles"][col], style, label=f"Cox profile {col}")
        ax.set(title=f"{s}: failure probability F(t)=1-S(t)", xlabel="cycles", ylim=(0, 1.02))
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_cox_coefficients(results: dict, out: Path) -> None:
    subs = results["subsets"]
    fig, axes = _grid(subs)
    for ax, s in zip(axes, subs, strict=False):
        c = results["survival"][s]["cox_coef"].copy()
        c["name"] = c["covariate"].str.replace("early_sensor_", "s")
        c = c.sort_values("coef")
        colors = np.where(c["p_value"] < 0.05, "#d62728", "#999999")
        ax.barh(c["name"], c["coef"], color=colors)
        ax.axvline(0, color="black", lw=0.8)
        ax.set(title=f"{s}: Cox coefficients (red: p<0.05)", xlabel="log hazard per 1 SD")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_pr_curves(results: dict, out: Path) -> None:
    subs = results["subsets"]
    fig, axes = _grid(subs)
    for ax, s in zip(axes, subs, strict=False):
        c = results["classifier"][s]
        for name, run in c["runs"].items():
            p, r, _ = precision_recall_curve(c["y_test"], run.test_scores)
            ax.plot(
                r,
                p,
                color=MODEL_COLORS[name],
                label=f"{name} (AP={run.test_metrics['pr_auc']:.2f})",
            )
        ax.axhline(c["y_test"].mean(), color="grey", ls=":", label="prevalence")
        ax.set(title=f"{s}: PR curve, official test rows", xlabel="recall", ylabel="precision")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_cost_curves(results: dict, out: Path) -> None:
    subs = results["subsets"]
    fig, axes = _grid(subs)
    for ax, s in zip(axes, subs, strict=False):
        c = results["classifier"][s]
        n = len(c["y_train"])
        for name, run in c["runs"].items():
            cc = run.cost_curve
            flagged = (cc["tp"] + cc["fp"]) / n
            ax.plot(flagged, cc["cost"] / n, color=MODEL_COLORS[name], label=name)
            best = cc["cost"].idxmin()
            ax.plot(flagged[best], cc["cost"][best] / n, "o", color=MODEL_COLORS[name])
        ax.set(
            title=f"{s}: out-of-fold cost per row",
            xlabel="fraction of rows flagged",
            ylabel="EUR per row",
            xscale="log",
        )
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _count_pmf(y: np.ndarray, mu: np.ndarray, alpha: float | None, k: np.ndarray) -> np.ndarray:
    pmf = np.zeros(len(k))
    for j, kk in enumerate(k):
        if alpha is None:
            pmf[j] = stats.poisson.pmf(kk, mu).sum()
        else:
            r = 1.0 / alpha
            pmf[j] = stats.nbinom.pmf(kk, r, r / (r + mu)).sum()
    return pmf


def plot_counts(results: dict, out: Path) -> None:
    cres = results["counts"]
    panels = [
        (s, cres["counts"][s]["events"].to_numpy(), cres["per_subset"][s])
        for s in results["subsets"]
    ]
    allev = np.concatenate([cres["counts"][s]["events"].to_numpy() for s in results["subsets"]])
    panels.append(("pooled", allev, cres["pooled"]))
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.ravel()
    for ax, (name, y, comp) in zip(axes, panels, strict=False):
        kmax = int(min(y.max(), 25))
        k = np.arange(0, kmax + 1)
        obs = np.array([(y == kk).sum() for kk in k])
        ax.bar(k, obs, color="#bbbbbb", label="observed")
        ax.plot(
            k, _count_pmf(y, comp.pred_poisson, None, k), "o-", color="#1f77b4", label="Poisson"
        )
        ax.plot(
            k, _count_pmf(y, comp.pred_nb, comp.alpha_nb, k), "s--", color="#d62728", label="NB2"
        )
        ax.set(title=f"{name}: engines by alarm count", xlabel="alarm events per engine")
        ax.legend(fontsize=8)
    for ax in axes[len(panels) :]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_policy_costs(results: dict, out: Path) -> None:
    subs = results["subsets"]
    keys = [
        "run_to_failure",
        "fixed_best",
        "fixed_conservative",
        "model_driven",
        "oracle_lower_bound",
    ]
    labels = {
        "run_to_failure": "run-to-failure",
        "fixed_best": "fixed (best I)",
        "fixed_conservative": "fixed (conservative I)",
        "model_driven": "model-driven",
        "oracle_lower_bound": "oracle bound",
    }
    data = {k: [] for k in keys}
    for s in subs:
        m = results["policy"][s]["outcome"].mean_cost_eur
        data["run_to_failure"].append(m["run_to_failure"])
        data["fixed_best"].append(
            next(v for n, v in m.items() if n.startswith("fixed_interval_best"))
        )
        data["fixed_conservative"].append(
            next(v for n, v in m.items() if n.startswith("fixed_interval_conservative"))
        )
        data["model_driven"].append(m["model_driven"])
        data["oracle_lower_bound"].append(m["oracle_lower_bound"])
    fig, ax = plt.subplots(figsize=(10, 4.5))
    w = 0.16
    x = np.arange(len(subs))
    for i, k in enumerate(keys):
        ax.bar(x + (i - 2) * w, np.array(data[k]) / 1000, w, label=labels[k])
    ax.set_xticks(x, subs)
    ax.set(
        ylabel="mean cost, kEUR per engine",
        title="Maintenance policy cost per engine",
        yscale="log",
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def pooled_sensitivity(results: dict) -> pd.DataFrame:
    """Engine-count-weighted average of per-subset sensitivity tables."""
    frames, weights = [], []
    for s in results["subsets"]:
        frames.append(results["policy"][s]["sensitivity"])
        weights.append(results["policy"][s]["n_engines"])
    base = frames[0][["failure_ratio", "lost_life_eur_per_cycle"]].copy()
    for col in ["run_to_failure", "fixed_interval_best", "model_driven"]:
        base[col] = sum(w * f[col].to_numpy() for w, f in zip(weights, frames, strict=True)) / sum(
            weights
        )
    base["model_saving_vs_rtf"] = base["run_to_failure"] - base["model_driven"]
    base["model_saving_vs_fixed"] = base["fixed_interval_best"] - base["model_driven"]
    return base


def plot_sensitivity(pooled: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, col, title in [
        (
            axes[0],
            "model_saving_vs_fixed",
            "Model-driven saving vs best fixed interval (EUR/engine)",
        ),
        (axes[1], "model_saving_vs_rtf", "Model-driven saving vs run-to-failure (EUR/engine)"),
    ]:
        pv = pooled.pivot(index="lost_life_eur_per_cycle", columns="failure_ratio", values=col)
        im = ax.imshow(pv.to_numpy(), origin="lower", aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(pv.columns)), [f"{c:g}x" for c in pv.columns])
        ax.set_yticks(range(len(pv.index)), [f"{i:g}" for i in pv.index])
        ax.set(
            xlabel="unplanned-failure cost / planned cost",
            ylabel="lost-life EUR per cycle",
            title=title,
        )
        ax.grid(False)
        for i in range(pv.shape[0]):
            for j in range(pv.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{pv.iat[i, j] / 1000:.0f}k",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8,
                )
        fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
