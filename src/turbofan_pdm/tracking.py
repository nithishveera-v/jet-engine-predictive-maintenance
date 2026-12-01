"""Local MLflow experiment tracking helpers."""

from __future__ import annotations

from pathlib import Path

import mlflow


def configure_mlflow(tracking_uri: str, experiment_name: str) -> str:
    """Point MLflow at a local directory (e.g. ./mlruns) and set the active experiment."""
    if "://" not in tracking_uri:
        uri_path = Path(tracking_uri).resolve()
        uri_path.mkdir(parents=True, exist_ok=True)
        resolved_uri = uri_path.as_uri()
    else:
        resolved_uri = tracking_uri

    mlflow.set_tracking_uri(resolved_uri)
    experiment = mlflow.set_experiment(experiment_name)
    return str(experiment.experiment_id)
