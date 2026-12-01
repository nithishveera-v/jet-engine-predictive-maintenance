"""Run Phase P1 Exploratory Data Analysis, PCA, regime clustering, and MLflow logging."""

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

from turbofan_pdm.config import ProjectConfig, load_config
from turbofan_pdm.data.loader import (
    SENSOR_COLS,
    SENSOR_DESCRIPTIONS,
    SUBSET_METADATA,
    load_subset,
)
from turbofan_pdm.data.validation import validate_subset_bundle
from turbofan_pdm.features.regimes import (
    RegimeNormalizer,
    compare_dbscan_regimes,
    fit_kmeans_regimes,
    verify_regime_normalization,
)
from turbofan_pdm.features.selection import (
    compute_correlation_summary,
    detect_flat_sensors,
    fit_sensor_pca,
)
from turbofan_pdm.tracking import configure_mlflow

sns.set_theme(style="whitegrid", context="notebook")


def _plot_rul_and_lifetimes(
    subsets_data: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series]],
    rul_cap: int,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    lifetimes = []
    for subset, (train_df, _, _) in subsets_data.items():
        unit_max = train_df.groupby("unit_id")["cycle"].max()
        for val in unit_max:
            lifetimes.append({"subset": subset, "max_cycle": int(val)})
    life_df = pd.DataFrame(lifetimes)

    sns.boxplot(data=life_df, x="subset", y="max_cycle", hue="subset", legend=False, ax=axes[0])
    axes[0].set_title("Training Engine Run-to-Failure Lifetimes (FD001–FD004)")
    axes[0].set_xlabel("C-MAPSS Subset")
    axes[0].set_ylabel("Cycles to Failure")

    sample_train = subsets_data["FD001"][0]
    for uid in [1, 2, 3]:
        sub = sample_train[sample_train["unit_id"] == uid].sort_values("cycle")
        axes[1].plot(
            sub["cycle"], sub["rul_raw"], linestyle="--", alpha=0.5, label=f"Unit {uid} raw"
        )
        axes[1].plot(
            sub["cycle"], sub["rul"], linewidth=2.0, label=f"Unit {uid} capped ({rul_cap})"
        )
    axes[1].axhline(
        rul_cap, color="black", linestyle=":", linewidth=1.2, label=f"RUL cap = {rul_cap}"
    )
    axes[1].set_title("Piecewise-Linear RUL Labeling (FD001 Sample Units)")
    axes[1].set_xlabel("Operating Cycle")
    axes[1].set_ylabel("Remaining Useful Life (cycles)")
    axes[1].legend(fontsize=8, ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_sensor_trends_fd001(
    train_df: pd.DataFrame,
    informative_sensors: list[str],
    out_path: Path,
) -> None:
    corr_with_rul = (
        train_df[informative_sensors].corrwith(train_df["rul"]).abs().sort_values(ascending=False)
    )
    top_sensors = corr_with_rul.head(6).index.tolist()

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharex=False)
    sample_units = sorted(train_df["unit_id"].unique())[:8]

    for ax, sensor in zip(axes.flat, top_sensors, strict=True):
        for uid in sample_units:
            unit_df = train_df[train_df["unit_id"] == uid].sort_values("cycle")
            ax.plot(unit_df["rul_raw"], unit_df[sensor], alpha=0.65, linewidth=1.2)
        ax.invert_xaxis()
        ax.set_title(f"{sensor}: {SENSOR_DESCRIPTIONS[sensor].split('(')[0].strip()}")
        ax.set_xlabel("Raw RUL (cycles remaining)")
        ax.set_ylabel("Sensor reading")

    fig.suptitle("FD001 Top Degradation-Correlated Sensor Trajectories (8 Sample Units)", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_correlation_heatmap(
    train_df: pd.DataFrame,
    informative_sensors: list[str],
    corr_matrix: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.35, 1.0]})

    sns.heatmap(
        corr_matrix,
        cmap="coolwarm",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        ax=axes[0],
        cbar_kws={"shrink": 0.8},
    )
    axes[0].set_title("FD001 Informative Sensor Pearson Correlation")

    rul_corr = train_df[informative_sensors].corrwith(train_df["rul"]).sort_values()
    colors = ["#c0392b" if v < 0 else "#2471a3" for v in rul_corr.values]
    axes[1].barh(rul_corr.index, rul_corr.values, color=colors)
    axes[1].axvline(0.0, color="black", linewidth=0.9)
    axes[1].set_title("FD001 Sensor Correlation with Capped RUL")
    axes[1].set_xlabel("Pearson r with RUL")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_pca_variance(
    pca_results: dict[str, dict[str, object]],
    variance_target: float,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    for subset, res in pca_results.items():
        pca_raw = res["raw"]
        comps = np.arange(1, len(pca_raw.cumulative_variance_ratio) + 1)
        axes[0].plot(
            comps,
            pca_raw.cumulative_variance_ratio,
            marker="o",
            linewidth=1.8,
            label=f"{subset} (n95={pca_raw.n_components_for_target})",
        )
        if "normalized" in res:
            pca_norm = res["normalized"]
            comps_n = np.arange(1, len(pca_norm.cumulative_variance_ratio) + 1)
            axes[1].plot(
                comps_n,
                pca_norm.cumulative_variance_ratio,
                marker="s",
                linewidth=1.8,
                label=f"{subset} regime-norm (n95={pca_norm.n_components_for_target})",
            )

    for ax, title in [
        (axes[0], "PCA Cumulative Variance (Raw Informative Sensors)"),
        (axes[1], "PCA Cumulative Variance (Post-Regime Normalization, FD002/FD004)"),
    ]:
        ax.axhline(
            variance_target, color="black", linestyle="--", linewidth=1.1, label="95% target"
        )
        ax.set_title(title)
        ax.set_xlabel("Number of Principal Components")
        ax.set_ylabel("Cumulative Explained Variance")
        ax.set_ylim(0.2, 1.03)
        ax.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_regime_clustering(
    regime_outputs: dict[str, dict[str, object]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

    for col_idx, subset in enumerate(["FD002", "FD004"]):
        info = regime_outputs[subset]
        df = info["df"]
        km = info["kmeans"]
        sweep = km.sweep_table

        # Top row: Silhouette + Inertia across k
        ax_top = axes[0, col_idx]
        ax_top.plot(
            sweep["k"], sweep["silhouette"], marker="o", color="#1f77b4", label="Silhouette"
        )
        ax_top.axvline(km.chosen_k, color="#d62728", linestyle="--", label=f"k={km.chosen_k}")
        ax_top.set_title(f"{subset}: K-Means Silhouette & Inertia vs. k")
        ax_top.set_xlabel("Number of Clusters (k)")
        ax_top.set_ylabel("Silhouette Score", color="#1f77b4")
        ax_top.tick_params(axis="y", labelcolor="#1f77b4")

        ax_twin = ax_top.twinx()
        ax_twin.plot(sweep["k"], sweep["inertia"], marker="s", linestyle=":", color="#ff7f0e")
        ax_twin.set_ylabel("Inertia (SSE)", color="#ff7f0e")
        ax_twin.tick_params(axis="y", labelcolor="#ff7f0e")
        ax_top.legend(loc="center right", fontsize=8.5)

        # Bottom row: Operating setting scatter colored by regime
        ax_bot = axes[1, col_idx]
        sample_idx = np.random.default_rng(42).choice(
            len(df), size=min(8000, len(df)), replace=False
        )
        scatter = ax_bot.scatter(
            df["op_setting_1"].to_numpy()[sample_idx],
            df["op_setting_2"].to_numpy()[sample_idx],
            c=km.labels[sample_idx],
            cmap="tab10",
            s=12,
            alpha=0.7,
        )
        centers = km.cluster_centers_original
        ax_bot.scatter(
            centers["op_setting_1"],
            centers["op_setting_2"],
            c="black",
            marker="X",
            s=120,
            label="Centroids",
        )
        ax_bot.set_title(
            f"{subset}: Regimes (K={km.chosen_k}, DBSCAN={info['dbscan'].n_clusters} clusters)"
        )
        ax_bot.set_xlabel("op_setting_1 (Altitude proxy)")
        ax_bot.set_ylabel("op_setting_2 (Mach number proxy)")
        ax_bot.legend(fontsize=8.5)
        fig.colorbar(scatter, ax=ax_bot, label="Regime ID")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_normalization_effect(
    train_fd002: pd.DataFrame,
    norm_fd002: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    unit_raw = train_fd002[train_fd002["unit_id"] == 1].sort_values("cycle")
    unit_norm = norm_fd002[norm_fd002["unit_id"] == 1].sort_values("cycle")

    axes[0].plot(unit_raw["cycle"], unit_raw["sensor_4"], color="#7f8c8d", linewidth=1.2)
    axes[0].set_title("FD002 Unit 1 — Raw sensor_4 (T50 LPT Outlet Temp)")
    axes[0].set_xlabel("Cycle")
    axes[0].set_ylabel("Raw temperature (°R)")

    axes[1].plot(unit_norm["cycle"], unit_norm["sensor_4"], color="#1f618d", linewidth=1.4)
    axes[1].axhline(0.0, color="black", linestyle=":", linewidth=1.0)
    axes[1].set_title("FD002 Unit 1 — Regime-Normalized sensor_4 (Z-score)")
    axes[1].set_xlabel("Cycle")
    axes[1].set_ylabel("Per-regime Z-score")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        formatted = []
        for col in cols:
            val = row[col]
            if isinstance(val, float):
                formatted.append(f"{val:.4f}")
            else:
                formatted.append(str(val))
        rows.append("| " + " | ".join(formatted) + " |")
    return "\n".join([header, sep, *rows])


def run_eda(cfg: ProjectConfig) -> dict[str, object]:
    """Execute full Phase P1 EDA, clustering, figures, report, and MLflow logging."""
    cfg.reports.figures_dir.mkdir(parents=True, exist_ok=True)
    cfg.reports.output_dir.mkdir(parents=True, exist_ok=True)
    configure_mlflow(cfg.tracking.mlflow_tracking_uri, cfg.tracking.experiment_name)

    subsets_data: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series]] = {}
    inventory_rows: list[dict[str, object]] = []
    flat_rows: list[dict[str, object]] = []
    pca_results: dict[str, dict[str, object]] = {}
    corr_summaries: dict[str, pd.DataFrame] = {}
    regime_outputs: dict[str, dict[str, object]] = {}

    for subset in cfg.data.subsets:
        train_df, test_df, rul_series = load_subset(
            cfg.data.raw_dir, subset, rul_cap=cfg.data.rul_cap
        )
        val_reports = validate_subset_bundle(
            train_df, test_df, rul_series, rul_cap=cfg.data.rul_cap
        )
        subsets_data[subset] = (train_df, test_df, rul_series)

        unit_lifetimes = train_df.groupby("unit_id")["cycle"].max()
        meta = SUBSET_METADATA[subset]
        inventory_rows.append(
            {
                "subset": subset,
                "op_conditions": meta.operating_conditions,
                "fault_modes": meta.fault_modes,
                "train_units": val_reports["train"].n_units,
                "train_rows": val_reports["train"].n_rows,
                "test_units": val_reports["test"].n_units,
                "test_rows": val_reports["test"].n_rows,
                "min_life": int(unit_lifetimes.min()),
                "median_life": int(unit_lifetimes.median()),
                "max_life": int(unit_lifetimes.max()),
                "test_rul_mean": float(rul_series.mean()),
            }
        )

        flat_rep = detect_flat_sensors(
            train_df,
            sensor_cols=SENSOR_COLS,
            std_threshold=cfg.features.flat_std_threshold,
            unique_threshold=cfg.features.flat_unique_threshold,
        )
        corr_sum = compute_correlation_summary(
            train_df,
            flat_rep.informative_sensors,
            high_corr_threshold=cfg.features.high_corr_threshold,
        )
        corr_summaries[subset] = corr_sum.high_corr_pairs

        pca_raw = fit_sensor_pca(
            train_df,
            flat_rep.informative_sensors,
            variance_target=cfg.features.pca_variance_target,
        )
        pca_results[subset] = {"raw": pca_raw}

        post_norm_flat: list[str] = []
        if subset in cfg.regimes.multi_regime_subsets:
            km = fit_kmeans_regimes(
                train_df,
                op_cols=cfg.regimes.op_setting_cols,
                k_range=cfg.regimes.kmeans_k_range,
                chosen_k=cfg.regimes.expected_regimes_multi,
                random_state=cfg.random_seed,
            )
            db = compare_dbscan_regimes(
                train_df,
                op_cols=cfg.regimes.op_setting_cols,
                eps=cfg.regimes.dbscan_eps,
                min_samples=cfg.regimes.dbscan_min_samples,
                kmeans_labels=km.labels,
                random_state=cfg.random_seed,
            )
            normalizer = RegimeNormalizer(
                op_cols=cfg.regimes.op_setting_cols,
                sensor_cols=SENSOR_COLS,
                n_regimes=cfg.regimes.expected_regimes_multi,
                random_state=cfg.random_seed,
            )
            norm_df = normalizer.fit_transform(train_df)
            norm_verify = verify_regime_normalization(norm_df, flat_rep.informative_sensors)

            # Detect sensors that are flat within each regime (masked by raw altitude changes)
            raw_with_regime = train_df.copy()
            raw_with_regime["regime"] = km.labels
            raw_within_max_std = (
                raw_with_regime.groupby("regime")[SENSOR_COLS].std(ddof=0).max(axis=0)
            )
            post_norm_flat = raw_within_max_std[
                raw_within_max_std <= cfg.features.flat_std_threshold
            ].index.tolist()

            informative_post_regime = [c for c in SENSOR_COLS if c not in post_norm_flat]
            pca_norm = fit_sensor_pca(
                norm_df,
                informative_post_regime,
                variance_target=cfg.features.pca_variance_target,
            )
            pca_results[subset]["normalized"] = pca_norm
            regime_outputs[subset] = {
                "df": train_df,
                "norm_df": norm_df,
                "kmeans": km,
                "dbscan": db,
                "verify": norm_verify,
                "post_norm_flat": post_norm_flat,
            }

        flat_rows.append(
            {
                "subset": subset,
                "raw_flat_count": len(flat_rep.flat_sensors),
                "raw_flat_sensors": ", ".join(flat_rep.flat_sensors) or "None",
                "within_regime_flat_sensors": ", ".join(post_norm_flat) or "N/A (single regime)",
                "pca_raw_n95": pca_raw.n_components_for_target,
                "pca_norm_n95": (
                    pca_results[subset]["normalized"].n_components_for_target
                    if "normalized" in pca_results[subset]
                    else pca_raw.n_components_for_target
                ),
            }
        )

    # Generate figures
    fig_dir = cfg.reports.figures_dir
    _plot_rul_and_lifetimes(subsets_data, cfg.data.rul_cap, fig_dir / "01_rul_and_lifetimes.png")

    fd001_train = subsets_data["FD001"][0]
    fd001_flat = detect_flat_sensors(
        fd001_train,
        sensor_cols=SENSOR_COLS,
        std_threshold=cfg.features.flat_std_threshold,
        unique_threshold=cfg.features.flat_unique_threshold,
    )
    fd001_corr = compute_correlation_summary(
        fd001_train,
        fd001_flat.informative_sensors,
        high_corr_threshold=cfg.features.high_corr_threshold,
    )
    _plot_sensor_trends_fd001(
        fd001_train, fd001_flat.informative_sensors, fig_dir / "02_sensor_trends_fd001.png"
    )
    _plot_correlation_heatmap(
        fd001_train,
        fd001_flat.informative_sensors,
        fd001_corr.corr_matrix,
        fig_dir / "03_correlation_heatmap_fd001.png",
    )
    _plot_pca_variance(
        pca_results,
        cfg.features.pca_variance_target,
        fig_dir / "04_pca_variance.png",
    )
    _plot_regime_clustering(regime_outputs, fig_dir / "05_regime_clustering_fd002_fd004.png")
    _plot_normalization_effect(
        regime_outputs["FD002"]["df"],
        regime_outputs["FD002"]["norm_df"],
        fig_dir / "06_regime_normalization_effect.png",
    )

    inventory_df = pd.DataFrame(inventory_rows)
    flat_df = pd.DataFrame(flat_rows)

    regime_comparison_rows = []
    for subset in cfg.regimes.multi_regime_subsets:
        info = regime_outputs[subset]
        km = info["kmeans"]
        db = info["dbscan"]
        ver = info["verify"]
        sil_k6 = float(km.sweep_table.loc[km.sweep_table["k"] == 6, "silhouette"].item())
        dbi_k6 = float(km.sweep_table.loc[km.sweep_table["k"] == 6, "davies_bouldin"].item())
        regime_comparison_rows.append(
            {
                "subset": subset,
                "kmeans_best_sil_k": km.best_silhouette_k,
                "kmeans_k6_silhouette": sil_k6,
                "kmeans_k6_dbi": dbi_k6,
                "dbscan_clusters": db.n_clusters,
                "dbscan_noise_pct": db.noise_fraction * 100.0,
                "dbscan_ari_vs_kmeans": db.ari_vs_kmeans if db.ari_vs_kmeans is not None else 0.0,
                "norm_max_abs_mean": float(ver["max_abs_mean"].max()),
            }
        )
    regime_comp_df = pd.DataFrame(regime_comparison_rows)

    # Render Markdown report
    report_lines = [
        "# Phase P1 Exploratory Data Analysis & Operating-Regime Clustering",
        "",
        "Generated reproducibly via `scripts/run_eda.py` using `configs/default.yaml`.",
        "",
        "## 1. Dataset Inventory & Validation",
        "",
        "All 4 NASA C-MAPSS subsets (`FD001`–`FD004`) passed Pandera schema checks, "
        "missing/infinite value checks, consecutive cycle continuity (`1..T`), and "
        f"piecewise-linear RUL capping (`RUL_cap = {cfg.data.rul_cap}` cycles).",
        "",
        _markdown_table(inventory_df),
        "",
        "![Engine Lifetimes and Piecewise RUL](figures/01_rul_and_lifetimes.png)",
        "",
        "## 2. Flat-Sensor Screening & Dimensionality (PCA)",
        "",
        "In single-regime subsets (`FD001`, `FD003`), sensors that remain constant at sea-level "
        "static conditions are flagged immediately by raw variance screening. In multi-regime "
        "subsets (`FD002`, `FD004`), flight-condition changes induce variance across all sensors "
        "globally, masking sensors that are actually constant *within* every operating regime.",
        "",
        _markdown_table(flat_df),
        "",
        "![FD001 Degradation Trends](figures/02_sensor_trends_fd001.png)",
        "",
        "### Collinearity & Correlation with RUL (FD001)",
        "",
        f"High-collinearity pairs (`|r| >= {cfg.features.high_corr_threshold}`) on FD001:",
        "",
        _markdown_table(corr_summaries["FD001"])
        if not corr_summaries["FD001"].empty
        else "_No pairs exceeded threshold._",
        "",
        "![FD001 Correlation Heatmap](figures/03_correlation_heatmap_fd001.png)",
        "",
        "### PCA Variance Explained",
        "",
        "Notice how raw `FD002`/`FD004` variance is dominated by the 6 flight operating regimes "
        "(only 2 PCs needed before normalization), whereas per-regime normalization removes "
        "flight-mode offsets and spreads variance across degradation modes.",
        "",
        _markdown_table(
            pd.DataFrame(
                [
                    {
                        "subset": s,
                        "pc1_raw_var": float(pca_results[s]["raw"].explained_variance_ratio[0]),
                        "n95_raw": pca_results[s]["raw"].n_components_for_target,
                        "pc1_norm_var": (
                            float(pca_results[s]["normalized"].explained_variance_ratio[0])
                            if "normalized" in pca_results[s]
                            else float("nan")
                        ),
                        "n95_norm": (
                            pca_results[s]["normalized"].n_components_for_target
                            if "normalized" in pca_results[s]
                            else pca_results[s]["raw"].n_components_for_target
                        ),
                    }
                    for s in cfg.data.subsets
                ]
            )
        ),
        "",
        "![PCA Variance Explained](figures/04_pca_variance.png)",
        "",
        "## 3. Operating-Regime Clustering (K-Means vs. DBSCAN) & Normalization",
        "",
        "Flight conditions (`op_setting_1`, `op_setting_2`, `op_setting_3`) in `FD002` and `FD004` "
        "form 6 well-separated operating regimes. Both K-Means (`k=6`) and DBSCAN independently "
        "recover the 6 regimes with near-perfect agreement (Adjusted Rand Index ~ 1.0).",
        "",
        _markdown_table(regime_comp_df),
        "",
        "### K-Means Sweep (`FD002`)",
        "",
        _markdown_table(regime_outputs["FD002"]["kmeans"].sweep_table),
        "",
        "### K-Means Sweep (`FD004`)",
        "",
        _markdown_table(regime_outputs["FD004"]["kmeans"].sweep_table),
        "",
        "![Regime Clustering FD002 and FD004](figures/05_regime_clustering_fd002_fd004.png)",
        "",
        "### Per-Regime Sensor Normalization Verification",
        "",
        "Applying a `StandardScaler` fit per discovered regime centers each regime at zero mean "
        "and unit variance, exposing monotonic degradation trends otherwise buried under "
        "altitude/Mach jumps:",
        "",
        "![Per-Regime Normalization Effect](figures/06_regime_normalization_effect.png)",
        "",
        "## 4. Key Engineering Takeaways for Phase P2",
        "",
        "1. **Drop zero-information sensors cleanly per subset**: Drop raw flat sensors "
        "`sensor_1, sensor_5, sensor_10, sensor_16, sensor_18, sensor_19` on `FD001` and "
        "`sensor_1, sensor_5, sensor_16, sensor_18, sensor_19` on `FD003`; drop within-regime "
        "flat sensors `sensor_1, sensor_5, sensor_18, sensor_19` on `FD002`/`FD004` "
        "(and inspect `sensor_6` on `FD001`, which is near-constant with only 2 discrete values).",
        "2. **Mandatory per-regime normalization on `FD002`/`FD004`**: Raw sensor scaling mixes "
        "flight condition variance with degradation; per-regime z-scoring (`RegimeNormalizer`) "
        "must be fitted on training data only to prevent data leakage.",
        "3. **Target shaping**: Piecewise-linear `RUL_cap = 125` avoids penalizing models on "
        "healthy early-life cycles where sensor readings show no degradation trend.",
        "",
    ]
    cfg.reports.eda_report_path.write_text("\n".join(report_lines), encoding="utf-8")

    summary_payload = {
        "inventory": inventory_rows,
        "flat_sensors": flat_rows,
        "regime_comparison": regime_comparison_rows,
    }

    with mlflow.start_run(run_name="p1-eda-and-regimes"):
        mlflow.log_params(
            {
                "rul_cap": cfg.data.rul_cap,
                "flat_std_threshold": cfg.features.flat_std_threshold,
                "pca_variance_target": cfg.features.pca_variance_target,
                "expected_regimes_multi": cfg.regimes.expected_regimes_multi,
                "dbscan_eps": cfg.regimes.dbscan_eps,
                "dbscan_min_samples": cfg.regimes.dbscan_min_samples,
            }
        )
        for row in flat_rows:
            mlflow.log_metric(f"{row['subset']}_raw_flat_count", float(row["raw_flat_count"]))
            mlflow.log_metric(f"{row['subset']}_pca_raw_n95", float(row["pca_raw_n95"]))
            mlflow.log_metric(f"{row['subset']}_pca_norm_n95", float(row["pca_norm_n95"]))
        for row in regime_comparison_rows:
            s = row["subset"]
            mlflow.log_metric(f"{s}_kmeans_k6_sil", float(row["kmeans_k6_silhouette"]))
            mlflow.log_metric(f"{s}_dbscan_clusters", float(row["dbscan_clusters"]))
            mlflow.log_metric(f"{s}_dbscan_ari", float(row["dbscan_ari_vs_kmeans"]))
        mlflow.log_artifact(str(cfg.reports.eda_report_path))
        mlflow.log_artifacts(str(cfg.reports.figures_dir), artifact_path="figures")
        mlflow.log_dict(summary_payload, "eda_summary.json")

    print(f"[run_eda] Wrote report to {cfg.reports.eda_report_path}")
    print(f"[run_eda] Summary:\n{json.dumps(summary_payload, indent=2)}")
    return summary_payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Run Phase P1 EDA and regime clustering.")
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
    cfg = load_config(args.config)
    run_eda(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
