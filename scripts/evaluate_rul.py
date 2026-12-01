"""Evaluate trained Phase P2 RUL models on official NASA C-MAPSS test sets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import seaborn as sns

from turbofan_pdm.config import load_config
from turbofan_pdm.data.loader import get_test_last_cycles, load_subset
from turbofan_pdm.models.metrics import evaluate_predictions, rmse
from turbofan_pdm.models.trainer import MODEL_NAMES, load_trained_bundle
from turbofan_pdm.tracking import configure_mlflow

sns.set_theme(style="whitegrid", context="notebook")

PUBLISHED_FD001_BASELINES: list[dict[str, str]] = [
    {
        "source": "Zheng et al. (2017), IEEE ICPHM — Deep LSTM (RUL cap 130)",
        "rmse_fd001": "16.14",
        "nasa_fd001": "338.0",
        "status": "reported in literature, not verified here",
    },
    {
        "source": "Li et al. (2018), Reliab. Eng. Syst. Saf. — Deep CNN (RUL cap 125)",
        "rmse_fd001": "12.61",
        "nasa_fd001": "273.7",
        "status": "reported in literature, not verified here",
    },
]


def _predict_test_last_cycle(
    pipeline: object,
    model: object,
    model_name: str,
    test_df: pd.DataFrame,
    sequence_length: int,
    rul_cap: int,
) -> np.ndarray:
    """Predict RUL at the last observed cycle for each test unit sorted by unit_id."""
    if model_name == "gru_rnn":
        X_seq, _, _ = pipeline.build_sequences(
            test_df, sequence_length=sequence_length, last_cycle_only=True
        )
        return model.predict(X_seq)

    X_tab, norm_df = pipeline.transform_tabular(test_df)
    last_idx = (
        norm_df.reset_index(drop=True).groupby("unit_id")["cycle"].idxmax().sort_index().to_numpy()
    )
    # Sort indices by unit_id ascending to align with RUL_FDxxx.txt
    last_units = norm_df.reset_index(drop=True).loc[last_idx, "unit_id"].to_numpy()
    order = np.argsort(last_units)
    X_last = X_tab[last_idx[order]]
    preds = np.clip(model.predict(X_last), 0.0, float(rul_cap))
    return preds.astype("float64")


def _plot_model_comparison(results_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    sns.barplot(data=results_df, x="subset", y="test_rmse", hue="model", ax=axes[0])
    axes[0].axhline(
        16.14, color="black", linestyle="--", linewidth=1.2, label="Zheng et al. (2017) FD001=16.14"
    )
    axes[0].set_title("Official Test RMSE (Last Cycle, Capped RUL=125)")
    axes[0].set_xlabel("C-MAPSS Subset")
    axes[0].set_ylabel("RMSE (cycles)")
    axes[0].legend(fontsize=7.5, ncol=2)

    sns.barplot(data=results_df, x="subset", y="test_nasa_score", hue="model", ax=axes[1])
    axes[1].set_yscale("log")
    axes[1].set_title("Official Test NASA Asymmetric Score (Log Scale)")
    axes[1].set_xlabel("C-MAPSS Subset")
    axes[1].set_ylabel("NASA Score (lower is better)")
    axes[1].legend(fontsize=7.5, ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_pred_vs_true(
    best_preds: dict[str, dict[str, object]],
    rul_cap: int,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.5))
    for ax, subset in zip(axes.flat, ["FD001", "FD002", "FD003", "FD004"], strict=True):
        info = best_preds[subset]
        yt = info["y_true"]
        yp = info["y_pred"]
        ax.scatter(yt, yp, alpha=0.7, s=28, edgecolors="white", linewidth=0.4)
        ax.plot([0, rul_cap], [0, rul_cap], "r--", linewidth=1.3, label="Ideal y = x")
        ax.set_title(
            f"{subset} — {info['model_name']} (RMSE={info['rmse']:.2f}, "
            f"NASA={info['nasa_score']:.1f})"
        )
        ax.set_xlabel("True RUL (capped at 125)")
        ax.set_ylabel("Predicted RUL")
        ax.set_xlim(-5, rul_cap + 5)
        ax.set_ylim(-5, rul_cap + 5)
        ax.legend(fontsize=8.5)

    fig.suptitle(
        "Predicted vs. True RUL on Official NASA Test Sets (CV-Selected Best Model)", y=1.01
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_error_distribution(
    best_preds: dict[str, dict[str, object]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.0))
    for ax, subset in zip(axes.flat, ["FD001", "FD002", "FD003", "FD004"], strict=True):
        info = best_preds[subset]
        errors = info["y_pred"] - info["y_true"]
        sns.histplot(errors, bins=24, kde=True, ax=ax, color="#2471a3")
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.2)
        ax.axvline(
            float(np.mean(errors)), color="#c0392b", linestyle=":", linewidth=1.4, label="Mean"
        )
        late_pct = float((errors > 0).mean() * 100.0)
        ax.set_title(
            f"{subset} ({info['model_name']}): mean={np.mean(errors):.2f}, late={late_pct:.1f}%"
        )
        ax.set_xlabel("Prediction Error (y_pred - y_true) [cycles]")
        ax.set_ylabel("Test Engines")
        ax.legend(fontsize=8.5)

    fig.suptitle("Test Prediction Error Distribution (Late Errors > 0 Penalized Heavily)", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        vals = [f"{row[c]:.2f}" if isinstance(row[c], float) else str(row[c]) for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def run_evaluation(config_path: Path) -> pd.DataFrame:
    """Evaluate all saved Phase P2 models and render reports/results_p2.md."""
    cfg = load_config(config_path)
    configure_mlflow(cfg.tracking.mlflow_tracking_uri, cfg.p2_models.mlflow_experiment_name)
    cfg.reports.figures_dir.mkdir(parents=True, exist_ok=True)

    train_summary_path = cfg.p2_models.models_dir / "training_summary.json"
    if not train_summary_path.exists():
        raise FileNotFoundError(
            f"Training summary not found at {train_summary_path}. Run `make train` first."
        )
    train_summary = json.loads(train_summary_path.read_text(encoding="utf-8"))

    rows: list[dict[str, object]] = []
    best_preds: dict[str, dict[str, object]] = {}

    for subset in cfg.data.subsets:
        _, test_df, rul_series = load_subset(cfg.data.raw_dir, subset, rul_cap=cfg.data.rul_cap)
        last_cycles = get_test_last_cycles(test_df, rul_series, rul_cap=cfg.data.rul_cap)
        y_true_capped = last_cycles["rul"].to_numpy(dtype="float64")
        y_true_raw = last_cycles["rul_raw"].to_numpy(dtype="float64")

        cv_lookup = {m["model"]: m["cv_rmse"] for m in train_summary[subset]["models"]}
        cv_best_name = train_summary[subset]["best_model_cv"]

        for model_name in MODEL_NAMES:
            pipeline, model = load_trained_bundle(
                cfg.p2_models.models_dir,
                subset=subset,
                model_name=model_name,
                device=cfg.p2_models.rnn_device,
            )
            y_pred = _predict_test_last_cycle(
                pipeline=pipeline,
                model=model,
                model_name=model_name,
                test_df=test_df,
                sequence_length=cfg.p2_models.sequence_length,
                rul_cap=cfg.data.rul_cap,
            )
            metrics = evaluate_predictions(y_true_capped, y_pred)
            uncapped_rmse = rmse(y_true_raw, y_pred)

            rows.append(
                {
                    "subset": subset,
                    "model": model_name,
                    "cv_rmse": float(cv_lookup[model_name]),
                    "test_rmse": metrics["rmse"],
                    "test_mae": metrics["mae"],
                    "test_nasa_score": metrics["nasa_score"],
                    "test_rmse_uncapped": uncapped_rmse,
                    "cv_selected": "YES" if model_name == cv_best_name else "",
                }
            )

            if model_name == cv_best_name:
                best_preds[subset] = {
                    "model_name": model_name,
                    "y_true": y_true_capped,
                    "y_pred": y_pred,
                    "rmse": metrics["rmse"],
                    "nasa_score": metrics["nasa_score"],
                }

    results_df = pd.DataFrame(rows)

    fig_dir = cfg.reports.figures_dir
    _plot_model_comparison(results_df, fig_dir / "p2_model_comparison.png")
    _plot_pred_vs_true(best_preds, cfg.data.rul_cap, fig_dir / "p2_pred_vs_true.png")
    _plot_error_distribution(best_preds, fig_dir / "p2_error_distribution.png")

    rmse_pivot = results_df.pivot(index="model", columns="subset", values="test_rmse").loc[
        list(MODEL_NAMES)
    ]
    nasa_pivot = results_df.pivot(index="model", columns="subset", values="test_nasa_score").loc[
        list(MODEL_NAMES)
    ]

    pivot_combined = pd.DataFrame(
        {
            "model": list(MODEL_NAMES),
            "FD001_RMSE": rmse_pivot["FD001"].to_numpy(),
            "FD001_NASA": nasa_pivot["FD001"].to_numpy(),
            "FD002_RMSE": rmse_pivot["FD002"].to_numpy(),
            "FD002_NASA": nasa_pivot["FD002"].to_numpy(),
            "FD003_RMSE": rmse_pivot["FD003"].to_numpy(),
            "FD003_NASA": nasa_pivot["FD003"].to_numpy(),
            "FD004_RMSE": rmse_pivot["FD004"].to_numpy(),
            "FD004_NASA": nasa_pivot["FD004"].to_numpy(),
        }
    )

    lit_df = pd.DataFrame(PUBLISHED_FD001_BASELINES)
    best_per_subset = results_df.loc[results_df.groupby("subset")["test_rmse"].idxmin()][
        ["subset", "model", "cv_rmse", "test_rmse", "test_nasa_score", "cv_selected"]
    ]

    report_lines = [
        "# Phase P2 Results — Remaining Useful Life (RUL) Regression",
        "",
        "Evaluated strictly on the **last observed cycle** of every engine in the official NASA "
        f"test sets (`test_FD001`–`test_FD004`) against ground-truth `RUL_FD001`–`RUL_FD004` "
        f"(piecewise-linear cap = {cfg.data.rul_cap} cycles). All preprocessing, regime "
        "normalization, and rolling statistics were fitted exclusively on training folds.",
        "",
        "## 1. Model × Subset Test Results (Capped RUL = 125)",
        "",
        _markdown_table(pivot_combined),
        "",
        "### Best Test RMSE per Subset & CV Selection Check",
        "",
        _markdown_table(best_per_subset),
        "",
        "### Detailed Metrics (Including GroupKFold CV & Uncapped RUL RMSE)",
        "",
        _markdown_table(results_df),
        "",
        "## 2. Published Literature Comparison (`FD001`)",
        "",
        "**Reported in literature, not verified here.** Figures below were written down from "
        "memory of the cited papers and were **not checked against the PDFs**; they may be wrong. "
        "Protocols (RUL cap, window, preprocessing) differ between papers, so treat them as "
        "context, not a like-for-like benchmark. Our GRU is a single run with a single seed.",
        "",
        _markdown_table(lit_df),
        "",
        "## 3. Diagnostic Plots",
        "",
        "![Model Comparison Across Subsets](figures/p2_model_comparison.png)",
        "",
        "![Predicted vs True RUL](figures/p2_pred_vs_true.png)",
        "",
        "![Error Distribution](figures/p2_error_distribution.png)",
        "",
    ]

    cfg.reports.results_p2_path.write_text("\n".join(report_lines), encoding="utf-8")

    with mlflow.start_run(run_name="p2-official-test-evaluation"):
        for _, row in results_df.iterrows():
            prefix = f"{row['subset']}_{row['model']}"
            mlflow.log_metric(f"{prefix}_test_rmse", float(row["test_rmse"]))
            mlflow.log_metric(f"{prefix}_test_nasa", float(row["test_nasa_score"]))
        mlflow.log_artifact(str(cfg.reports.results_p2_path))
        mlflow.log_artifacts(str(fig_dir), artifact_path="figures")

    print(f"[evaluate_rul] Wrote evaluation report to {cfg.reports.results_p2_path}")
    print(pivot_combined.to_string(index=False))
    return results_df


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Evaluate Phase P2 RUL models.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML config file.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    run_evaluation(args.config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
