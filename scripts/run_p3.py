"""Run Phase P3: survival analysis, 30-cycle classifier, fleet counts, policy simulation.

Usage: python scripts/run_p3.py --config configs/default.yaml [--subsets FD001 FD002]
Writes reports/results_p3.md and reports/figures/p3_*.png. Intermediate results are cached in
<models_dir>/p3/results.joblib so the report can be re-rendered with --report-only.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from turbofan_pdm.classification import (  # noqa: E402
    best_model_by_pr_auc,
    classifier_costs,
    fit_deployable_classifier,
    prepare_folds,
    run_classifiers,
    save_classifier_bundle,
)
from turbofan_pdm.classification.pipeline import make_pipeline_for  # noqa: E402
from turbofan_pdm.config import ProjectConfig, load_config  # noqa: E402
from turbofan_pdm.counts import alarm_event_counts, compare_count_models  # noqa: E402
from turbofan_pdm.data.loader import attach_test_rul, load_subset  # noqa: E402
from turbofan_pdm.p3_report import write_report  # noqa: E402
from turbofan_pdm.policy import cost_sensitivity, simulate_policies  # noqa: E402
from turbofan_pdm.survival import (  # noqa: E402
    build_engine_table,
    check_proportional_hazards,
    conditional_failure_probability,
    failure_probability_curve,
    fit_cox,
    fit_kaplan_meier,
    logrank_two_groups,
    risk_profile_curves,
)


def n_regimes_for(cfg: ProjectConfig, subset: str) -> int:
    return cfg.regimes.expected_regimes_multi if subset in cfg.regimes.multi_regime_subsets else 1


def survival_stage(cfg: ProjectConfig, subset: str, train, test, rul) -> dict:
    sc = cfg.p3.survival
    pipe = make_pipeline_for(cfg, n_regimes_for(cfg, subset)).fit(train)
    table = build_engine_table(train, test, rul, pipe, sc.early_life_cycles)
    feats = [c for c in table.columns if c.startswith("early_")]
    tr = table[table.source == "train"].reset_index(drop=True)
    te = table[table.source == "test"].reset_index(drop=True)
    te_true = te.assign(duration=te["true_life"], event=1)

    km_train = fit_kaplan_meier(tr["duration"], tr["event"], f"{subset} train (complete)")
    km_pooled = fit_kaplan_meier(
        table["duration"], table["event"], f"{subset} train+test (censored)"
    )
    km_oracle = fit_kaplan_meier(
        np.concatenate([tr["duration"], te["true_life"]]),
        np.ones(len(table)),
        f"{subset} train+test (true lifetimes)",
    )
    cox = fit_cox(tr, feats, sc.cox_penalizer)
    ph = check_proportional_hazards(cox, tr, sc.ph_alpha)
    coef = cox.model.summary[["coef", "exp(coef)", "p"]].reset_index()
    coef.columns = ["covariate", "coef", "hazard_ratio", "p_value"]
    surv_profiles = risk_profile_curves(cox, tr, sc.risk_profile_quantiles, sc.curve_max_cycle)
    fcurve = failure_probability_curve(km_train, sc.curve_max_cycle)
    surv_km = 1.0 - fcurve
    horizon = sc.conditional_horizon
    return {
        "n_train": len(tr),
        "n_test_censored": len(te),
        "km_train": km_train,
        "km_pooled": km_pooled,
        "km_oracle": km_oracle,
        "median_train": float(km_train.median_survival_time_),
        "median_pooled": float(km_pooled.median_survival_time_),
        "median_oracle": float(km_oracle.median_survival_time_),
        "failure_curve": fcurve,
        "conditional": {
            age: conditional_failure_probability(surv_km, age, horizon)
            for age in (100, 150, 200, 250)
        },
        "cox_coef": coef,
        "cox_train_c": cox.train_concordance,
        "cox_test_c": cox.concordance(te_true, "duration", "event"),
        "ph": ph,
        "profiles": surv_profiles,
        "life_train": tr["duration"].to_numpy(),
        "life_test_true": te["true_life"].to_numpy(),
    }


def classifier_stage(cfg: ProjectConfig, subset: str, train, test, rul) -> dict:
    p3 = cfg.p3
    nreg = n_regimes_for(cfg, subset)
    fn, fp = classifier_costs(p3.costs, p3.classifier.horizon_cycles)
    test_lab = attach_test_rul(test, rul, cfg.data.rul_cap).reset_index(drop=True)
    folds = prepare_folds(train, cfg, nreg)
    runs = run_classifiers(train, test_lab, folds, cfg, nreg, fn, fp)
    # Deployable bundle for the API/dashboard: best out-of-fold PR-AUC, frozen cost threshold.
    best = best_model_by_pr_auc(runs)
    bundle = fit_deployable_classifier(train, cfg, subset, nreg, best, runs[best].threshold)
    save_classifier_bundle(cfg.p2_models.models_dir, bundle)
    fold_of_row = np.zeros(len(train), dtype=int)
    for fd in folds:
        fold_of_row[fd.val_idx] = fd.fold
    y_test = (test_lab["rul_raw"].to_numpy() <= p3.classifier.horizon_cycles).astype(int)
    last_idx = test_lab.groupby("unit_id")["cycle"].idxmax().to_numpy()
    return {
        "runs": runs,
        "cost_fn": fn,
        "cost_fp": fp,
        "fold_of_row": fold_of_row,
        "y_test": y_test,
        "last_idx": last_idx,
        "y_train": (train["rul_raw"].to_numpy() <= p3.classifier.horizon_cycles).astype(int),
    }


def counts_stage(cfg: ProjectConfig, per_subset_counts: dict[str, pd.DataFrame]) -> dict:
    cc = cfg.p3.counts
    out: dict = {"per_subset": {}, "counts": per_subset_counts}
    for s, c in per_subset_counts.items():
        out["per_subset"][s] = compare_count_models(
            c["events"].to_numpy(), c["life"].to_numpy(), None, cc.overdispersion_alpha
        )
    allc = pd.concat([c.assign(subset=s) for s, c in per_subset_counts.items()], ignore_index=True)
    dummies = pd.get_dummies(allc["subset"], drop_first=True).astype(float)
    out["pooled"] = compare_count_models(
        allc["events"].to_numpy(), allc["life"].to_numpy(), dummies, cc.overdispersion_alpha
    )
    return out


def policy_stage(cfg: ProjectConfig, train, clf: dict) -> dict:
    pol = cfg.p3.policy
    run = clf["runs"][pol.primary_model]
    oof = run.oof_scores
    units = train["unit_id"].to_numpy()
    uniq = np.unique(units)
    engine_scores, life, fold_of_engine = [], [], []
    for u in uniq:
        idx = np.flatnonzero(units == u)
        order = np.argsort(train["cycle"].to_numpy()[idx])
        idx = idx[order]
        engine_scores.append(oof[idx])
        life.append(float(train["cycle"].to_numpy()[idx].max()))
        fold_of_engine.append(int(clf["fold_of_row"][idx[0]]))
    life_a, fold_a = np.array(life), np.array(fold_of_engine)

    by_model: dict[str, dict[str, float]] = {}
    for name, other in clf["runs"].items():
        scores_m = [
            other.oof_scores[
                np.flatnonzero(units == u)[
                    np.argsort(train["cycle"].to_numpy()[np.flatnonzero(units == u)])
                ]
            ]
            for u in uniq
        ]
        o = simulate_policies(
            scores_m,
            life_a,
            fold_a,
            cfg.p3.costs,
            pol.fixed_interval_grid,
            pol.alarm_consecutive,
            pol.threshold_candidates,
            classifier_threshold=other.threshold,
        )
        by_model[name] = {
            "model_driven": o.mean_cost_eur["model_driven"],
            "model_driven_classifier_threshold": o.mean_cost_eur[
                "model_driven_classifier_threshold"
            ],
            "failure_rate": o.failure_rate["model_driven"],
            "lost_life": o.mean_lost_life_cycles["model_driven"],
        }
    outcome = simulate_policies(
        engine_scores,
        life_a,
        fold_a,
        cfg.p3.costs,
        pol.fixed_interval_grid,
        pol.alarm_consecutive,
        pol.threshold_candidates,
        classifier_threshold=run.threshold,
    )
    sens = cost_sensitivity(
        engine_scores,
        life_a,
        fold_a,
        cfg.p3.costs,
        pol.sensitivity_failure_ratios,
        pol.sensitivity_lost_life_eur_per_cycle,
        pol.fixed_interval_grid,
        pol.alarm_consecutive,
        pol.threshold_candidates,
    )
    return {
        "outcome": outcome,
        "sensitivity": sens,
        "n_engines": len(life_a),
        "by_model": by_model,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--subsets", nargs="*", default=None)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")

    cfg = load_config(args.config, base_dir=ROOT)
    if cfg.p3 is None:
        raise SystemExit("configs: missing 'p3' section.")
    cache = cfg.p2_models.models_dir / "p3" / "results.joblib"
    cache.parent.mkdir(parents=True, exist_ok=True)

    if args.report_only:
        results = joblib.load(cache)
    else:
        subsets = args.subsets or cfg.data.subsets
        results: dict = {"subsets": subsets, "survival": {}, "classifier": {}, "policy": {}}
        counts: dict[str, pd.DataFrame] = {}
        for s in subsets:
            print(f"[{s}] loading", flush=True)
            train, test, rul = load_subset(cfg.data.raw_dir, s, cfg.data.rul_cap)
            print(f"[{s}] survival", flush=True)
            results["survival"][s] = survival_stage(cfg, s, train, test, rul)
            print(f"[{s}] classifiers (GroupKFold)", flush=True)
            clf = classifier_stage(cfg, s, train, test, rul)
            results["classifier"][s] = clf
            print(f"[{s}] policy simulation", flush=True)
            results["policy"][s] = policy_stage(cfg, train, clf)
            pipe = make_pipeline_for(cfg, n_regimes_for(cfg, s)).fit(train)
            counts[s] = alarm_event_counts(
                train, pipe, cfg.p3.counts.baseline_cycles, cfg.p3.counts.alarm_sigma
            )
        print("fleet counts", flush=True)
        results["counts"] = counts_stage(cfg, counts)
        lives = {s: results["survival"][s]["life_train"] for s in subsets}
        results["logrank"] = {}
        for a, b, why in [
            ("FD001", "FD003", "fault modes 1 vs 2, 1 condition"),
            ("FD002", "FD004", "fault modes 1 vs 2, 6 conditions"),
            ("FD001", "FD002", "1 vs 6 conditions, 1 fault mode"),
        ]:
            if a in lives and b in lives:
                results["logrank"][f"{a} vs {b}"] = {
                    "why": why,
                    **logrank_two_groups(
                        lives[a], np.ones(len(lives[a])), lives[b], np.ones(len(lives[b]))
                    ),
                }
        results["cfg_costs"] = cfg.p3.costs
        joblib.dump(results, cache)

    out = write_report(results, cfg)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
