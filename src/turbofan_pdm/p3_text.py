"""Prose helpers and table formatting for the Phase P3 report."""

from __future__ import annotations

import numpy as np
import pandas as pd


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    """GitHub-flavoured markdown table without optional dependencies."""
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, float | np.floating):
                cells.append("nan" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _eur(v: float) -> str:
    return f"{v:,.0f}"


def _censoring_note(res: dict) -> str:
    diffs = {
        s: res["survival"][s]["median_pooled"] - res["survival"][s]["median_oracle"]
        for s in res["subsets"]
    }
    worst = max(diffs, key=lambda k: abs(diffs[k]))
    return (
        "Pooling the censored test engines shifts the median by "
        + ", ".join(f"{d:+.0f} ({s})" for s, d in diffs.items())
        + " cycles relative to the true-lifetime curve (largest in "
        + worst
        + "). The shift is expected: the "
        "test trajectories were cut at a point tied to each engine's true life, so censoring is *informative* "
        "and violates Kaplan-Meier's independent-censoring assumption. Treat the train-only (complete) curve "
        "as the primary estimate and the pooled curve as a demonstration of the bias."
    )


def _cox_note(res: dict) -> str:
    c = {s: res["survival"][s]["cox_test_c"] for s in res["subsets"]}
    low = [s for s, v in c.items() if v < 0.56]
    high = [s for s, v in c.items() if v >= 0.56]
    txt = "Held-out C-index: " + ", ".join(f"{s} {v:.2f}" for s, v in c.items()) + ". "
    if low:
        txt += (
            f"For {', '.join(low)} it is close to chance: the engine's early-life sensor means say almost "
            "nothing about when it will fail. "
        )
    if high:
        txt += (
            f"For {', '.join(high)} it is moderate. A plausible but *untested* reason is that these subsets "
            "contain two fault modes and early offsets partly identify the mode; this was not verified. "
        )
    txt += "Individual wear paths diverge after the first cycles, which fixed covariates cannot capture."
    return txt


def _ph_note(res: dict) -> str:
    tot = sum(int(res["survival"][s]["ph"]["violated"].sum()) for s in res["subsets"])
    m = sum(len(res["survival"][s]["ph"]) for s in res["subsets"])
    bonf = sum(int(res["survival"][s]["ph"]["violated_bonferroni"].sum()) for s in res["subsets"])
    return (
        f"Across all subsets {tot} of {m} covariate tests reject at the raw level (about {0.05 * m:.1f} expected "
        f"by chance) and {bonf} after Bonferroni correction, so there is no evidence against proportional hazards "
        "for these covariates. This is absence of evidence rather than proof: the covariates are weak, so the "
        "test has limited power, and the check covers only the Cox model on early-life features."
    )


def _counts_explanation(res: dict) -> str:
    pooled = res["counts"]["pooled"]
    ps = res["counts"]["per_subset"]
    nb = [s for s, c in ps.items() if c.chosen == "negative_binomial"]
    under = [s for s, c in ps.items() if c.var_count < c.mean_count]
    txt = (
        "**Choice and reasoning.** For the fleet as a whole (all four subsets with subset effects in the mean) "
        f"the variance is {pooled.var_count:.1f} against a mean of {pooled.mean_count:.1f} and "
        f"Pearson chi2/df is {pooled.pearson_dispersion:.2f}. Poisson assumes variance equals mean, and the "
        f"tests reject that: LR p = {pooled.lr_p:.2g}, Cameron-Trivedi p = {pooled.cameron_trivedi_p:.2g}; "
        f"NB lowers AIC from {pooled.aic_poisson:.0f} to {pooled.aic_nb:.0f}. "
        f"**Fleet-level model: {pooled.chosen.replace('_', ' ')}.** "
        "Engines differ in degradation intensity, and a gamma-distributed intensity mixed into a Poisson "
        "process is exactly a negative binomial, which is why extra variance is the natural expectation for a fleet. "
        "Overdispersion also understates standard errors under Poisson, so confidence intervals on subset effects "
        "would be too narrow. "
    )
    txt += (
        f"Per subset the evidence is mixed: negative binomial wins only in {', '.join(nb) if nb else 'none'}; "
        "elsewhere the simpler Poisson is kept by the pre-set rule. "
    )
    if under:
        txt += (
            f"{', '.join(under)} is *under*dispersed (variance below mean, Pearson chi2/df < 1). NB cannot model that "
            "(its alpha is pinned at ~0 and it reduces to Poisson); a generalised Poisson or Conway-Maxwell-Poisson "
            "model would, but was not fitted. "
        )
    txt += (
        "Caveat: the counts are constructed from a threshold rule (see above), so over- or underdispersion "
        "partly reflects how that rule behaves on noisy sensors, not field fault physics."
    )
    return txt


def _by_model_table(res: dict) -> pd.DataFrame:
    rows = []
    for s in res["subsets"]:
        for name, v in res["policy"][s]["by_model"].items():
            rows.append(
                {
                    "subset": s,
                    "classifier": name,
                    "model-driven EUR/engine": v["model_driven"],
                    "unplanned failure rate": v["failure_rate"],
                    "mean lost life (cycles)": v["lost_life"],
                    "EUR/engine with per-row cost threshold": v[
                        "model_driven_classifier_threshold"
                    ],
                }
            )
    return pd.DataFrame(rows)
