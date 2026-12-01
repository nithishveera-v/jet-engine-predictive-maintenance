# Turbofan Predictive Maintenance (`turbofan-pdm`)

Industry-grade predictive maintenance pipeline for the NASA C-MAPSS turbofan engine degradation dataset (`FD001`–`FD004`).

## Project Status

- **Phase P1 (Setup, Data, Validation & EDA)**: Repository skeleton, deterministic SHA-256 data downloader, Pandera schema & domain validation, piecewise-linear RUL labeling (cap = 125 cycles), flat-sensor screening, correlation & PCA analysis, operating-regime clustering (`K-Means` vs `DBSCAN`), and per-regime sensor normalization (`FD002`/`FD004`).
- **Phase P2 (RUL Regression Models)**: Shared leakage-free feature pipeline, `GroupKFold` CV selection across `naive_mean`, `lasso`, `ridge`, `random_forest`, `hist_gbr`, and PyTorch `gru_rnn` (sequence window 30), local `./mlruns` tracking, and official last-cycle evaluation (`RMSE` + NASA asymmetric score) in `reports/results_p2.md`.

## Quickstart

```bash
make setup     # Create Python 3.11+ .venv and install pinned dependencies
make data      # Download & SHA-256 verify NASA C-MAPSS (FD001-FD004) into data/raw/
make eda       # Run EDA + clustering pipeline, log to ./mlruns, execute 01_eda.ipynb
make train     # Train & GroupKFold-select P2 RUL models (FD001-FD004 -> models/)
make evaluate  # Evaluate on official NASA test sets -> reports/results_p2.md
make serve     # FastAPI on :8000 (/health, /predict, docs at /docs)
make dashboard # Streamlit on :8501 (fleet, engine trend, model comparison, drift)
make drift     # KS-test train-vs-test sensor drift -> reports/drift.{md,html}
make docker    # docker compose build (api + dashboard; mount ./models and ./data/raw)
make test      # Run pytest unit & leakage suite
make lint      # Run ruff lint & format checks
```

## Serving (Phase P4)

`POST /predict` takes `{"subset": "FD001", "unit_id": 7, "cycles": [{cycle, op_setting_1..3, sensor_1..21}, ...]}`
and returns the predicted RUL from the best CV-selected model for that subset plus a 30-cycle
risk flag. The flag is a **placeholder** (`predicted RUL <= 30`) until the P3 classifier is merged.
Fewer than 30 cycles returns a `warning` (the GRU pads the front). Models are read from
`TURBOFAN_MODELS_DIR` (default `models/`). Through the API, the last-cycle test RMSE equals P2
(FD001 13.93, FD004 13.10). The drift report compares train vs. test with a KS test; test engines
stop before failure, so some shift is expected by construction.

## Structure

```text
configs/default.yaml         # Pipeline, feature, regime, and MLflow config
scripts/download_data.py     # SHA-256 verified NASA C-MAPSS downloader
scripts/run_eda.py           # Reproducible EDA, PCA, clustering & MLflow logging
src/turbofan_pdm/            # Core Python package (config, data, features, tracking)
notebooks/01_eda.ipynb       # Executed exploratory data analysis notebook
reports/eda.md               # Rendered EDA & regime clustering report + figures
tests/                       # Unit & validation tests
```
