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
make test      # Run pytest unit & leakage suite
make lint      # Run ruff lint & format checks
```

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
