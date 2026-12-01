"""Render reports/results_p3.md and figures from cached Phase P3 results."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from turbofan_pdm import p3_figures as fig
from turbofan_pdm.config import ProjectConfig
from turbofan_pdm.p3_text import (
    _by_model_table,
    _censoring_note,
    _counts_explanation,
    _cox_note,
    _eur,
    _ph_note,
    md_table,
)


def _survival_section(res: dict, cfg: ProjectConfig) -> str:
    subs = res["subsets"]
    sc = cfg.p3.survival
    rows, cox_rows, ph_rows = [], [], []
    for s in subs:
        r = res["survival"][s]
        ph = r["ph"]
        rows.append(
            {
                "subset": s,
                "train engines (failed)": r["n_train"],
                "test engines (censored)": r["n_test_censored"],
                "median life, train KM": r["median_train"],
                "median, train+test censored KM": r["median_pooled"],
                "median, train+test true lives": r["median_oracle"],
            }
        )
        cox_rows.append(
            {
                "subset": s,
                "covariates": len(r["cox_coef"]),
                "C-index (train, in-sample)": r["cox_train_c"],
                "C-index (test engines, true lives)": r["cox_test_c"],
                "covariates with p<0.05": int((r["cox_coef"]["p_value"] < 0.05).sum()),
            }
        )
        ph_rows.append(
            {
                "subset": s,
                "covariates tested": len(ph),
                f"violations (p<{sc.ph_alpha})": int(ph["violated"].sum()),
                f"expected by chance (~{sc.ph_alpha}*m)": round(sc.ph_alpha * len(ph), 1),
                "Bonferroni violations": int(ph["violated_bonferroni"].sum()),
                "smallest p": float(ph["p_value"].min()),
                "worst covariate": ph.loc[ph["p_value"].idxmin(), "covariate"],
            }
        )
    lr = pd.DataFrame(
        [
            {
                "comparison": k,
                "setting": v["why"],
                "log-rank statistic": v["test_statistic"],
                "p-value": v["p_value"],
            }
            for k, v in res.get("logrank", {}).items()
        ]
    )
    cond = pd.DataFrame(
        [
            {
                "subset": s,
                **{
                    f"alive at {a}": res["survival"][s]["conditional"][a]
                    for a in (100, 150, 200, 250)
                },
            }
            for s in subs
        ]
    )
    parts = [
        "## 2. Survival analysis\n",
        "**Set-up.** Each engine is one subject. Training engines run to failure (event = 1). Official test "
        "engines stop before failure and are right-censored at their last observed cycle (event = 0); their "
        "true failure cycle (last cycle + NASA `RUL_FDxxx`) is used only to *evaluate*, never to fit. "
        "Cox covariates are the mean of each regime-normalised informative sensor over the engine's first "
        f"{sc.early_life_cycles} cycles, so they are known long before failure (no look-ahead). Covariates are "
        f"standardised; ridge penalty {sc.cox_penalizer}.\n",
        "### 2.1 Kaplan-Meier\n",
        md_table(pd.DataFrame(rows), "{:.1f}"),
        "\nThe censored estimate (orange dashed) is compared with an oracle curve built from true lifetimes "
        "(green dotted). " + _censoring_note(res) + " Log-rank tests between subsets:\n",
        md_table(lr, "{:.4g}") if len(lr) else "_(subset pairs not all run)_",
        "\n![Kaplan-Meier curves](figures/p3_km_curves.png)\n",
        "### 2.2 Cox proportional hazards\n",
        md_table(pd.DataFrame(cox_rows), "{:.3f}"),
        "\nC-index 0.5 is chance. The in-sample value is optimistic; the test-engine value is the honest one. "
        + _cox_note(res)
        + " Coefficients:\n",
        "![Cox coefficients](figures/p3_cox_coefficients.png)\n",
        "### 2.3 Proportional-hazards check\n",
        "Schoenfeld-residual test (rank time). With `m` covariates about `0.05*m` rejections are expected "
        "by chance, so raw and Bonferroni-adjusted counts are both shown.\n",
        md_table(pd.DataFrame(ph_rows), "{:.3f}"),
        "\n" + _ph_note(res),
        "\n### 2.4 Failure probability over time\n",
        "F(t) = 1 - S(t), Kaplan-Meier (black) with Cox curves of three real engines at the 10th/50th/90th "
        "percentile of predicted risk. Spread between the Cox profiles measures how much the covariates "
        "separate engines.\n",
        "![Failure probability](figures/p3_failure_probability.png)\n",
        f"Conditional probability of failing within the next {sc.conditional_horizon} cycles given the engine "
        "is alive at the stated age (Kaplan-Meier):\n",
        md_table(cond, "{:.3f}"),
    ]
    return "\n".join(parts)


def _classifier_section(res: dict, cfg: ProjectConfig) -> str:
    subs = res["subsets"]
    ccfg = cfg.p3.classifier
    any_c = res["classifier"][subs[0]]
    cv_rows, test_rows, last_rows, pr_rows = [], [], [], []
    for s in subs:
        c = res["classifier"][s]
        for name, run in c["runs"].items():
            m, t, la, d = (
                run.cv_metrics,
                run.test_metrics,
                run.test_last_metrics,
                run.default_threshold_test_metrics,
            )
            cv_rows.append(
                {
                    "subset": s,
                    "model": name,
                    "threshold": run.threshold,
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "F1": m["f1"],
                    "PR-AUC": m["pr_auc"],
                    "cost EUR/row": m["cost_per_row_eur"],
                }
            )
            test_rows.append(
                {
                    "subset": s,
                    "model": name,
                    "precision": t["precision"],
                    "recall": t["recall"],
                    "F1": t["f1"],
                    "PR-AUC": t["pr_auc"],
                    "cost EUR/row": t["cost_per_row_eur"],
                    "positives/rows": f"{int(t['n_positive'])}/{int(t['n'])}",
                }
            )
            last_rows.append(
                {
                    "subset": s,
                    "model": name,
                    "precision": la["precision"],
                    "recall": la["recall"],
                    "F1": la["f1"],
                    "PR-AUC": la["pr_auc"],
                    "positives/engines": f"{int(la['n_positive'])}/{int(la['n'])}",
                }
            )
            pr_rows.append(
                {
                    "subset": s,
                    "model": name,
                    "F1 @ default thr": d["f1"],
                    "recall @ default thr": d["recall"],
                    "cost EUR/row @ default": d["cost_per_row_eur"],
                    "cost EUR/row @ cost thr": t["cost_per_row_eur"],
                }
            )
    best = pd.DataFrame(cv_rows).sort_values("PR-AUC", ascending=False).groupby("subset").head(1)
    parts = [
        "## 3. Classifier: fails within 30 cycles\n",
        f"**Label.** A row (engine, cycle) is positive if the engine's true remaining life is "
        f"<= {ccfg.horizon_cycles} cycles (uncapped RUL; the 125-cycle cap is a regression device and not used here). "
        "**Features.** The P2 leakage-free pipeline: flat-sensor removal, per-regime normalisation, causal rolling "
        "mean/std/delta over 5 and 15 cycles; it is re-fitted inside every fold. **Validation.** "
        f"GroupKFold by engine ({ccfg.cv_folds} folds), so no engine appears in both training and validation. "
        f"The SVM trains on a seeded random subsample of at most {ccfg.svm_max_train_rows} rows per fit "
        "(RBF kernel cost grows quadratically); the other two use all rows.\n",
        f"**Threshold by explicit cost.** Missing a failing cycle costs EUR {_eur(any_c['cost_fn'])} "
        f"(unplanned failure minus planned maintenance); a false alarm costs EUR {_eur(any_c['cost_fp'])} "
        "(planned visit plus half the horizon of forfeited life). The threshold minimises this total on "
        "out-of-fold training scores and is then frozen for the test set. Because a false alarm is ~11x "
        "cheaper than a miss, the chosen thresholds sit low and favour recall. "
        "These per-row costs are a proxy; section 5 prices whole engine lifecycles.\n",
        "### 3.1 Out-of-fold training results (threshold chosen here)\n",
        md_table(pd.DataFrame(cv_rows), "{:.3f}"),
        "\n### 3.2 Official test set, all test cycles\n",
        "Every cycle of every test engine is labelled from its true remaining life (last cycle + `RUL_FDxxx`). "
        "Test trajectories are truncated well before failure, so positives are rare (see last column); "
        "PR-AUC must be read against that prevalence.\n",
        md_table(pd.DataFrame(test_rows), "{:.3f}"),
        "\n### 3.3 Official test set, last observed cycle per engine\n",
        "One row per engine, the point where the NASA RUL file is the benchmark. Few positives per subset, "
        "so these figures are noisy (one engine moves recall by several points).\n",
        md_table(pd.DataFrame(last_rows), "{:.3f}"),
        "\n### 3.4 Cost threshold vs default threshold (test, all cycles)\n",
        md_table(pd.DataFrame(pr_rows), "{:.3f}"),
        "\nBest model per subset by out-of-fold PR-AUC: "
        + "; ".join(
            f"{r['subset']} -> {r['model']} ({r['PR-AUC']:.3f})" for _, r in best.iterrows()
        )
        + ".\n",
        "![Precision-recall curves](figures/p3_pr_curves.png)\n",
        "![Cost curves](figures/p3_cost_curves.png)",
    ]
    return "\n".join(parts)


def _counts_section(res: dict, cfg: ProjectConfig) -> str:
    cc = cfg.p3.counts
    rows = []
    items = [(s, res["counts"]["per_subset"][s]) for s in res["subsets"]] + [
        ("pooled (subset effects)", res["counts"]["pooled"])
    ]
    for name, c in items:
        rows.append(
            {
                "scope": name,
                "engines": c.n,
                "mean": c.mean_count,
                "variance": c.var_count,
                "Pearson chi2/df": c.pearson_dispersion,
                "CT t": c.cameron_trivedi_t,
                "CT p (alpha>0)": c.cameron_trivedi_p,
                "LR stat": c.lr_stat,
                "LR p": c.lr_p,
                "NB alpha": c.alpha_nb,
                "AIC Poisson": c.aic_poisson,
                "AIC NB": c.aic_nb,
                "chosen": c.chosen,
            }
        )
    reasons = "\n".join(f"- **{n}**: {c.reason}" for n, c in items)
    parts = [
        "## 4. Fleet fault counts: Poisson vs negative binomial\n",
        "**What is counted.** C-MAPSS has no logged fault events, so the count is *constructed*: an alarm event "
        "is a rising edge of a health-index exceedance. The index is the mean of regime-normalised sensors "
        "oriented so that up = more degraded; the limit is the healthy-reference mean plus "
        f"{cc.alarm_sigma:g} standard deviations, with the first {cc.baseline_cycles} cycles of every engine as "
        "reference. The count per engine is the number of separate excursions above the limit during its life, "
        "with the engine's life length as exposure (log offset). It is a monitoring statistic derived from the "
        "simulation, not a field fault count.\n",
        "**Models.** Poisson regression (variance = mean) and negative binomial NB2 (variance = mean + alpha*mean^2), "
        "both with log(life) offset. The pooled fit adds one indicator per subset, so overdispersion is not "
        "just between-subset differences in the mean. **Tests.** Pearson chi2/df (about 1 under Poisson); "
        "Cameron-Trivedi auxiliary regression (alpha > 0); likelihood-ratio test of alpha = 0 using the "
        "50:50 chi2(0)/chi2(1) boundary mixture. **Decision rule fixed in advance:** choose NB only if the LR "
        f"test rejects at {cc.overdispersion_alpha} *and* NB has the lower AIC; otherwise keep the simpler Poisson.\n",
        md_table(pd.DataFrame(rows), "{:.3f}"),
        "\nDecisions:\n",
        reasons,
        "\n" + _counts_explanation(res),
        "\n![Alarm counts per engine](figures/p3_counts.png)",
    ]
    return "\n".join(parts)


def _policy_section(res: dict, cfg: ProjectConfig, pooled: pd.DataFrame) -> str:
    costs = cfg.p3.costs
    pol = cfg.p3.policy
    tables = []
    pooled_rows: dict[str, float] = {}
    total_n = sum(res["policy"][s]["n_engines"] for s in res["subsets"])
    for s in res["subsets"]:
        out = res["policy"][s]["outcome"]
        t = out.table()
        t.insert(0, "subset", s)
        tables.append(t)
        for name, cost in out.mean_cost_eur.items():
            key = (
                "fixed_best"
                if name.startswith("fixed_interval_best")
                else "fixed_conservative"
                if name.startswith("fixed_interval_conservative")
                else name
            )
            pooled_rows[key] = pooled_rows.get(key, 0.0) + cost * out.n_engines / total_n
    per = pd.concat(tables, ignore_index=True)
    per.columns = [
        "subset",
        "policy",
        "EUR/engine",
        "saving vs RTF (EUR)",
        "saving vs RTF (%)",
        "unplanned failure rate",
        "mean lost life (cycles)",
    ]
    pooled_df = pd.DataFrame(
        [
            {
                "policy": k,
                "EUR/engine (engine-weighted over 4 subsets)": v,
                "saving vs run-to-failure (EUR)": pooled_rows["run_to_failure"] - v,
            }
            for k, v in pooled_rows.items()
        ]
    )
    # break-even: smallest failure ratio at which model beats fixed, at the base lost-life value
    base = pooled[np.isclose(pooled["lost_life_eur_per_cycle"], costs.lost_life_eur_per_cycle)]
    beats = (
        base[base["model_beats_fixed"]]["failure_ratio"]
        if "model_beats_fixed" in base
        else pd.Series(dtype=float)
    )
    pooled_view = pooled.copy()
    for c in [
        "run_to_failure",
        "fixed_interval_best",
        "model_driven",
        "model_saving_vs_rtf",
        "model_saving_vs_fixed",
    ]:
        pooled_view[c] = pooled_view[c].map(_eur)
    parts = [
        "## 5. Maintenance policy simulation\n",
        "**Assumed costs (illustrative, in `configs/default.yaml`; C-MAPSS contains no money):** "
        f"planned maintenance EUR {_eur(costs.planned_maintenance_eur)}, unplanned in-service failure "
        f"EUR {_eur(costs.unplanned_failure_eur)} ({costs.unplanned_failure_eur / costs.planned_maintenance_eur:g}x), "
        f"forfeited useful life EUR {costs.lost_life_eur_per_cycle:g} per cycle of remaining life. "
        "Every euro figure below is a function of these three numbers.\n",
        "**Engine histories.** The training engines of each subset (known failure cycle), "
        f"{total_n} engines in total. **Policies.** *Run-to-failure*: never remove. *Fixed-interval*: remove every "
        f"engine at the same age I, scanned over {pol.fixed_interval_grid[0]}-{pol.fixed_interval_grid[-1]} "
        "(best I tuned in-sample on the fleet; one parameter, so little optimism, but not zero) and a "
        "*conservative* I at the fleet's 10th percentile of life. *Model-driven*: remove at the first cycle where the "
        f"out-of-fold `{pol.primary_model}` score stays above a threshold for {pol.alarm_consecutive} consecutive cycles; "
        "the threshold applied to each fold's engines is chosen on the *other* folds' engines. "
        "`model_driven_classifier_threshold` uses the per-row cost threshold from section 3 instead. "
        "*Oracle*: removal one cycle before failure, a bound no real policy can reach. "
        "Cost of one engine: planned removal at t < T costs planned + lost-life x (T - t); otherwise "
        "the unplanned-failure cost.\n",
        "### 5.1 Euros per engine, per subset\n",
        md_table(per, "{:,.2f}"),
        "\n**Which classifier drives the policy.** The configured primary model is "
        f"`{pol.primary_model}` (best out-of-fold PR-AUC in most subsets, section 3.1); the table shows the "
        "model-driven cost for every classifier so the choice can be checked. The last column uses the "
        "per-row cost threshold from section 3: it flags roughly 40-50 cycles early because the per-row cost "
        "counts every false-alarm cycle separately while a lifecycle needs only one alarm, so the per-row "
        "threshold is too eager for this policy and the policy-tuned threshold is used instead.\n",
        md_table(_by_model_table(res), "{:,.3f}"),
        "\nCheapest classifier for the policy per subset: "
        + ", ".join(
            f"{s} -> "
            + min(
                res["policy"][s]["by_model"],
                key=lambda m: res["policy"][s]["by_model"][m]["model_driven"],
            )
            for s in res["subsets"]
        )
        + ". Best PR-AUC and lowest lifecycle cost need not coincide, because the policy depends on how early "
        "and how stably the score crosses a threshold, not on ranking quality over all rows.",
        "\n### 5.2 Fleet total\n",
        md_table(pooled_df, "{:,.0f}"),
        "\n![Policy cost per engine](figures/p3_policy_costs.png)\n",
        "### 5.3 Sensitivity to the cost assumptions\n",
        "Every cell re-tunes the fixed interval and the model threshold and re-simulates, pooled over the four "
        "subsets (engine-weighted). Rows: forfeited-life value; columns: unplanned / planned cost ratio. "
        "At 0 EUR per cycle early removal is free, so any early policy ties at the planned cost and the "
        "fixed interval collapses to the smallest value in the grid; that row is degenerate, not informative.\n",
        "![Sensitivity](figures/p3_sensitivity.png)\n",
        md_table(
            pooled_view[
                [
                    "failure_ratio",
                    "lost_life_eur_per_cycle",
                    "run_to_failure",
                    "fixed_interval_best",
                    "model_driven",
                    "model_saving_vs_fixed",
                ]
            ].rename(
                columns={
                    "failure_ratio": "fail/planned",
                    "lost_life_eur_per_cycle": "lost-life EUR/cycle",
                    "run_to_failure": "RTF",
                    "fixed_interval_best": "fixed best",
                    "model_driven": "model",
                    "model_saving_vs_fixed": "model saving vs fixed",
                }
            ),
            "{:}",
        ),
        "\nModel-driven beats run-to-failure in "
        f"{int(pooled['model_beats_rtf'].sum()) if 'model_beats_rtf' in pooled else 'n/a'} of {len(pooled)} grid cells "
        f"and the best fixed interval in {int(pooled['model_beats_fixed'].sum()) if 'model_beats_fixed' in pooled else 'n/a'}."
        + (
            f" At the base lost-life value it beats fixed-interval from a failure ratio of {beats.min():g}x upward."
            if len(beats)
            else ""
        )
        + " The cells where it does not beat the fixed interval are the zero lost-life row, where both tie at "
        "the planned-maintenance cost.\n",
        "**Why the fixed interval does so well.** C-MAPSS lifetimes are bounded below (shortest training engine: 128 cycles in "
        "three subsets, 145 in FD003), so an interval near the shortest life almost never fails an engine; its cost is "
        "the forfeited life of the engines that live longer. The best interval is tuned on the same engines it is "
        "scored on, which flatters it slightly. A real fleet with rarer early failures would need a more "
        "conservative interval; the 'conservative' row (10th percentile of life) shows that case.\n",
        "**Limits of this simulation.** (1) Costs are assumptions. (2) Histories are simulated engines. "
        "(3) Policies are evaluated on training engines with out-of-fold scores because the official test "
        "engines stop before failure, so their failure cycle is unobservable in simulation. "
        "(4) One removal decision per engine; no renewal cycles, spares, scheduling or shop capacity. "
        "(5) A model alarm at the failure cycle counts as a failure.",
    ]
    return "\n".join(parts)


def write_report(results: dict, cfg: ProjectConfig) -> Path:
    """Write figures and the markdown report; returns the report path."""
    assert cfg.p3 is not None
    figdir = cfg.reports.figures_dir
    figdir.mkdir(parents=True, exist_ok=True)
    fig.plot_km(results, figdir / "p3_km_curves.png")
    fig.plot_failure_probability(results, figdir / "p3_failure_probability.png")
    fig.plot_cox_coefficients(results, figdir / "p3_cox_coefficients.png")
    fig.plot_pr_curves(results, figdir / "p3_pr_curves.png")
    fig.plot_cost_curves(results, figdir / "p3_cost_curves.png")
    fig.plot_counts(results, figdir / "p3_counts.png")
    fig.plot_policy_costs(results, figdir / "p3_policy_costs.png")
    pooled = fig.pooled_sensitivity(results)
    pooled["model_beats_fixed"] = pooled["model_saving_vs_fixed"] > 0
    pooled["model_beats_rtf"] = pooled["model_saving_vs_rtf"] > 0
    fig.plot_sensitivity(pooled, figdir / "p3_sensitivity.png")

    intro = (
        "# Phase P3 Results: Survival, Failure Classifier, Fleet Counts, Maintenance Policy\n\n"
        "Generated by `make p3` (`scripts/run_p3.py`). Data: NASA C-MAPSS FD001-FD004 (simulated engines, "
        "not field data). All fitted preprocessing is fitted on training engines only; cross-validation "
        "groups by engine. **All euro amounts rest on assumed costs (section 5) and are illustrative.**\n"
    )
    limits = (
        "## 6. Limitations and what was not verified\n\n"
        "- All data are simulated C-MAPSS engines; nothing here shows the same savings in a real fleet.\n"
        "- Euro figures follow from three assumed costs (`configs/default.yaml`); only the sensitivity analysis "
        "says how far conclusions travel.\n"
        "- Single run, single seed (`random_seed` in config). No confidence intervals on the classifier or "
        "policy numbers; differences of a few percent between classifiers should not be over-read.\n"
        "- The RBF SVM is trained on a random subsample (see section 3) and is therefore not a like-for-like "
        "comparison with the other two on training-set size.\n"
        "- Test-set classifier numbers use a threshold fixed on training out-of-fold scores; the test set was "
        "not used to tune anything. Test trajectories are truncated, so test prevalence (about 2-3 percent) is "
        "far below training prevalence (about 15 percent), which lowers precision at a fixed threshold.\n"
        "- The Cox covariates are early-life sensor means only; no time-varying covariates were tried.\n"
        "- Alarm counts are constructed from a threshold rule, not logged faults.\n"
        "- lifelines and statsmodels results were not cross-checked against another implementation; unit tests "
        "check them on synthetic data with known answers.\n"
    )
    body = [
        intro,
        _survival_section(results, cfg),
        _classifier_section(results, cfg),
        _counts_section(results, cfg),
        _policy_section(results, cfg, pooled),
        limits,
    ]
    out = cfg.p3.results_p3_path
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n\n".join(body) + "\n", encoding="utf-8")
    return out
