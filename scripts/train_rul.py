"""Train Phase P2 RUL models across FD001-FD004 with engine-grouped CV and MLflow logging."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from turbofan_pdm.config import load_config
from turbofan_pdm.data.loader import load_subset
from turbofan_pdm.data.validation import validate_subset_bundle
from turbofan_pdm.models.trainer import train_subset_models
from turbofan_pdm.tracking import configure_mlflow


def run_training(
    config_path: Path,
    subsets: list[str] | None = None,
    force: bool = False,
) -> dict[str, object]:
    """Train all RUL models for the requested C-MAPSS subsets."""
    cfg = load_config(config_path)
    configure_mlflow(cfg.tracking.mlflow_tracking_uri, cfg.p2_models.mlflow_experiment_name)
    target_subsets = subsets or cfg.data.subsets

    all_summaries: dict[str, object] = {}
    for subset in target_subsets:
        print(f"[train_rul] Loading and validating {subset} ...")
        train_df, test_df, rul_series = load_subset(
            cfg.data.raw_dir, subset, rul_cap=cfg.data.rul_cap
        )
        validate_subset_bundle(train_df, test_df, rul_series, rul_cap=cfg.data.rul_cap)

        summary = train_subset_models(
            subset=subset, train_df=train_df, cfg=cfg, log_mlflow=True, force=force
        )

        # Persist canonical best_model.<ext> per subset selected strictly by GroupKFold CV RMSE
        subset_dir = cfg.p2_models.models_dir / subset
        best_res = next(r for r in summary.results if r.model_name == summary.best_model_name)
        best_dest = subset_dir / f"best_model{best_res.artifact_path.suffix}"
        shutil.copy2(best_res.artifact_path, best_dest)

        all_summaries[subset] = {
            "n_regimes": summary.n_regimes,
            "best_model_cv": summary.best_model_name,
            "best_artifact": str(best_dest),
            "models": [
                {
                    "model": r.model_name,
                    "cv_rmse": r.cv_rmse,
                    "cv_mae": r.cv_mae,
                    "cv_nasa_score": r.cv_nasa_score,
                    "best_params": r.best_params,
                }
                for r in summary.results
            ],
        }
        print(
            f"[train_rul] {subset}: best CV model = {summary.best_model_name} "
            f"(CV RMSE = {best_res.cv_rmse:.3f})"
        )

    cfg.p2_models.models_dir.mkdir(parents=True, exist_ok=True)
    summary_path = cfg.p2_models.models_dir / "training_summary.json"
    summary_path.write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    print(f"[train_rul] Saved training summary to {summary_path}")
    return all_summaries


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Train Phase P2 RUL models.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--subsets",
        nargs="*",
        default=None,
        help="Optional subset list (default: from config).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Retrain models even if cached artifacts already exist.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    run_training(args.config, subsets=args.subsets, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
