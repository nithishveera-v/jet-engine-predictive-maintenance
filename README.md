# Jet Engine Predictive Maintenance (NASA C-MAPSS turbofan data)

Predictive maintenance for jet-engine fleets on the NASA C-MAPSS simulation data (`FD001`–`FD004`): remaining-useful-life (RUL) regression, survival analysis, a cost-tuned "fails within 30 cycles" classifier, fleet fault-count models, and a maintenance-policy simulation, served through a FastAPI endpoint and a Streamlit dashboard.

**Live demo:** https://jet-engine-pdm.streamlit.app

**Business result (simulated engines, assumed costs).** With assumed costs of EUR 20,000 for planned maintenance, EUR 250,000 for an unplanned in-service failure and EUR 150 per cycle of forfeited life, a classifier-driven removal policy costs **EUR 23,124 per engine** against EUR 250,000 for run-to-failure and EUR 35,301 for the best fixed service interval (engine-weighted over 709 training engines; theoretical oracle: EUR 20,150). In the sensitivity grid the model-driven policy beats run-to-failure in 25 of 25 cost scenarios and the best fixed interval in 20 of 25. The euro figures follow entirely from assumed costs and simulated data; see [Limitations](#limitations).

Author: [nithishveera-v](https://github.com/nithishveera-v) · License: MIT · Python 3.11–3.13

## Architecture

```mermaid
flowchart LR
    A[NASA C-MAPSS<br/>FD001-FD004<br/>SHA-256 verified download] --> B[Validation<br/>Pandera schema + domain checks]
    B --> C[Features<br/>regime normalisation<br/>causal rolling stats<br/>fitted on train folds only]
    C --> D[P2: RUL regression<br/>baseline, Lasso, Ridge, RF,<br/>HistGBR, GRU<br/>GroupKFold by engine]
    C --> E[P3: 30-cycle classifier<br/>LogReg, RBF-SVM, RF<br/>cost-optimal threshold]
    B --> F[P3: survival + counts<br/>Kaplan-Meier, Cox PH,<br/>Poisson vs NegBin]
    E --> G[P3: maintenance policy<br/>simulation in EUR]
    D --> H[models/ bundles<br/>gitignored]
    E --> H
    H --> I[FastAPI /predict<br/>RUL + risk flag + model name]
    H --> J[Streamlit dashboard<br/>fleet, engine, models, drift, cost]
    B --> K[Drift report<br/>KS test train vs test]
    D --> L[(MLflow ./mlruns)]
    E --> L
```

## Results

All numbers below are copied from the generated reports ([`reports/results_p2.md`](reports/results_p2.md), [`reports/results_p3.md`](reports/results_p3.md)). Single run, single seed (42), no confidence intervals.

### P2: RUL regression, official test sets, last cycle per engine (RMSE in cycles, RUL capped at 125)

| model | FD001 | FD002 | FD003 | FD004 |
| --- | --- | --- | --- | --- |
| naive_mean | 41.94 | 44.93 | 43.70 | 45.57 |
| lasso | 18.91 | 17.46 | 18.83 | 21.14 |
| ridge | 18.86 | 17.61 | 18.65 | 21.05 |
| random_forest | 16.77 | 15.35 | 17.20 | 17.95 |
| hist_gbr | 16.86 | 15.29 | 15.42 | 16.82 |
| **gru_rnn** (selected by cross-validation in all four subsets) | **13.93** | **13.41** | **10.69** | **13.10** |

NASA asymmetric score of the GRU (lower is better): FD001 464.86, FD002 862.38, FD003 306.61, FD004 943.42.

**Literature (reported in literature, not verified here).** Two FD001 figures were written down from memory of the papers and have not been checked against the PDFs: Zheng et al. (2017) deep LSTM, RMSE 16.14; Li et al. (2018) deep CNN, RMSE 12.61. Protocols (RUL cap, window, preprocessing) differ between papers, so this is context, not a like-for-like benchmark.

### P3: classifier for "fails within 30 cycles"

Threshold chosen on out-of-fold training scores by explicit cost (missed failing cycle EUR 230,000, false-alarm cycle EUR 22,250; assumed), then frozen. GroupKFold by engine. Logistic regression has the best out-of-fold PR-AUC in FD001–FD003 (0.969, 0.959, 0.975), random forest in FD004 (0.942).

Official test set, last observed cycle per engine (few positives, noisy):

| subset | model | precision | recall | F1 | PR-AUC | positives/engines |
| --- | --- | --- | --- | --- | --- | --- |
| FD001 | logistic_regression | 0.833 | 1.000 | 0.909 | 0.974 | 25/100 |
| FD002 | logistic_regression | 0.709 | 1.000 | 0.830 | 0.991 | 61/259 |
| FD003 | logistic_regression | 0.833 | 1.000 | 0.909 | 0.984 | 20/100 |
| FD004 | random_forest | 0.703 | 0.981 | 0.819 | 0.936 | 53/248 |

Official test set, all cycles (positives are rare, 2–3 percent, so precision is lower): logistic regression precision 0.546 / 0.441 / 0.600 and recall 0.943 / 0.968 / 0.959 for FD001 / FD002 / FD003; FD004 random forest precision 0.457, recall 0.938. Moving from the default threshold to the cost threshold lowers cost per row, for example FD001 logistic regression from EUR 1,728 to EUR 775.

### P3: maintenance policy (EUR per engine, engine-weighted over the four subsets, 709 training engines)

| policy | EUR/engine | saving vs run-to-failure (EUR) |
| --- | --- | --- |
| run_to_failure | 250,000 | 0 |
| fixed_best (interval tuned in-sample) | 35,301 | 214,699 |
| fixed_conservative (10th percentile of life) | 54,486 | 195,514 |
| **model_driven** (classifier, policy-tuned threshold) | **23,124** | **226,876** |
| model_driven_classifier_threshold (per-row cost threshold) | 27,275 | 222,725 |
| oracle_lower_bound | 20,150 | 229,850 |

Sensitivity (unplanned/planned cost ratio 2–50, lost-life value EUR 0–600 per cycle): model-driven beats run-to-failure in 25 of 25 grid cells and the best fixed interval in 20 of 25; the five cells where it does not are the zero lost-life row, where every early policy ties. The fixed interval does well because simulated lifetimes have a hard lower bound (128 cycles minimum in three subsets); a real fleet with rarer early failures would favour the model more.

### P3: survival and fleet counts

- Kaplan-Meier median life (train engines): FD001 199, FD002 199, FD003 220, FD004 234 cycles. Log-rank tests separate fault mode 1 from 2 (FD001 vs FD003 p = 3.8e-05; FD002 vs FD004 p = 1.0e-13) but not 1 vs 6 operating conditions (FD001 vs FD002 p = 0.87).
- Cox model on early-life sensor means is weak: held-out C-index 0.52 / 0.53 / 0.69 / 0.68 (0.5 is chance). Proportional hazards: no evidence against it (0 of 65 covariate tests after Bonferroni).
- Alarm counts per engine: negative binomial preferred at fleet level (pooled LR p = 9.1e-06, AIC 3248 vs 3264); per subset only FD002 rejects Poisson by the pre-set rule.

### Drift

KS tests of train vs test sensor distributions ([`reports/drift.md`](reports/drift.md)): FD001 has 14 of 24 features flagged; the report notes that test engines are truncated before failure, so some shift is expected by construction and is not by itself a sensor problem.

## Quickstart

```bash
make setup       # create .venv, install pinned dependencies (Python 3.11+)
make data        # download and SHA-256 verify NASA C-MAPSS into data/raw/
make train       # P2: train and cross-validate RUL models -> models/
make evaluate    # P2: official test evaluation -> reports/results_p2.md
make p3          # P3: survival, classifier, counts, policy -> reports/results_p3.md
                 #     also writes models/<subset>/failure_classifier.joblib for serving
make serve       # FastAPI on :8000 (/health, /predict, docs at /docs)
make dashboard   # Streamlit on :8501 (falls back to demo_artifacts/ without models/)
make test lint   # pytest and ruff
```

Also: `make eda` (EDA notebook and report), `make drift` (KS drift report), `make docker` (compose build).

`POST /predict` takes `{"subset": "FD001", "unit_id": 7, "cycles": [{"cycle": 1, "op_setting_1": ..., "sensor_21": ...}, ...]}` and returns the predicted RUL and a 30-cycle risk flag:

```json
{
  "rul_cycles": 41.3,
  "risk_30_cycles": {
    "horizon_cycles": 30, "at_risk": true,
    "source": "p3_classifier", "model": "logistic_regression", "score": 0.8123
  }
}
```

The flag comes from the P3 classifier of that subset (best out-of-fold PR-AUC) at its cost-optimal threshold; `model` names the classifier and `score` is its raw score. If `make p3` has not been run, `source` is `rul_threshold_fallback` (flag = predicted RUL ≤ 30) and `model` is `rul_threshold`. Fewer than 30 cycles of history returns a `warning`. The dashboard uses the same flag. Models are read from `TURBOFAN_MODELS_DIR` (default `models/`).

## Live demo

The dashboard is the **Jet Engine Health Monitor**: a light, table-first UI for maintenance engineers with top tabs (Fleet, Engine, Models, Drift, Maintenance cost). Fleet shows a row of fleet statistics (Critical RUL ≤ 30, Watch 31-60, Healthy > 60), a sortable engine table with status dots and a predicted-RUL histogram; Engine shows the predicted RUL with a bullet bar and the RUL trend against the 30-cycle threshold; Models compares all models per subset with grouped bars (best model per subset in blue); Drift shows the KS statistic per sensor; Maintenance cost compares the P3 policies per engine (euro figures are labelled as assumptions; the bundled `demo_artifacts/p3_policy.json` is written by `scripts/build_demo_artifacts.py`).

![Fleet tab](docs/figures/dashboard_fleet.png)
![Engine tab](docs/figures/dashboard_engine.png)
![Models tab](docs/figures/dashboard_models.png)
![Drift tab](docs/figures/dashboard_drift.png)
![Maintenance cost tab](docs/figures/dashboard_cost.png)

Try the dashboard in the browser: **https://jet-engine-pdm.streamlit.app**. It serves the four official C-MAPSS test sets with the best model per subset (a GRU network) and the 30-cycle failure classifier, using the small bundle in `demo_artifacts/` (about 8 MB: models, feature pipelines, gzipped test trajectories, end-of-life RUL labels; no training data, no random forests). The data is simulated, not a real fleet.

Deploy your own copy on [Streamlit Community Cloud](https://share.streamlit.io) (free):

1. Fork or use this repository on your GitHub account and make sure `demo_artifacts/` is committed.
2. Go to <https://share.streamlit.io>, sign in with GitHub and click **Create app** (**New app**).
3. Choose **Deploy a public app from GitHub**, then set Repository to `<your-user>/jet-engine-predictive-maintenance`, Branch to `main` and Main file path to `streamlit_app.py`.
4. Under **Advanced settings** pick Python 3.12, then click **Deploy**. The first build installs `requirements.txt` (CPU-only PyTorch) and takes a few minutes.
5. Optionally set a custom subdomain, then paste the final URL over the placeholder above.

How it works: `streamlit_app.py` runs the dashboard in `src/turbofan_pdm/dashboard/app.py`. When `models/` has no trained bundles (a fresh clone), the dashboard falls back to `demo_artifacts/` automatically. Overrides: `TURBOFAN_MODELS_DIR`, `TURBOFAN_RAW_DIR`, `TURBOFAN_DEMO_DIR`, and `TURBOFAN_FORCE_DEMO=1` to use the demo bundle even when `models/` exists. One model bundle is held in memory at a time. Run it locally with `streamlit run streamlit_app.py`; rebuild the bundle after retraining with `python scripts/build_demo_artifacts.py`.

## Repository layout

```text
configs/default.yaml            all hyperparameters, costs (assumed) and paths
scripts/                        download_data, run_eda, train_rul, evaluate_rul, run_p3, drift_report,
                                build_demo_artifacts
src/turbofan_pdm/
  data/                         loader, Pandera validation
  features/                     regime clustering/normalisation, leakage-free pipeline
  models/                       RUL models, GRU trainer, metrics (RMSE, NASA score)
  survival/ counts/             Kaplan-Meier, Cox, PH check; Poisson vs negative binomial
  classification/               30-cycle classifiers, cost threshold, deployable bundle
  policy/                       maintenance-policy simulation, cost sensitivity
  monitoring/                   KS drift
  api/ dashboard/               FastAPI service, Streamlit app
tests/                          pytest suite (synthetic data; no download needed)
demo_artifacts/                 small model + test-data bundle for the hosted dashboard
streamlit_app.py, requirements.txt, .streamlit/   Streamlit Community Cloud entry point and config
reports/                        eda.md, results_p2.md, results_p3.md, drift.md, figures/
docs/                           model_card.md, eu_ai_act.md
notebooks/01_eda.ipynb          executed EDA notebook
Dockerfile, docker-compose.yml, .github/workflows/ci.yml
```

## Limitations

- **Simulated data.** C-MAPSS is a physics simulation, not field data. Nothing here shows the same savings or accuracy on a real fleet.
- **Assumed costs.** The three euro figures in `configs/default.yaml` are illustrative; C-MAPSS has no cost information. Every euro result scales with them; use the sensitivity table, not the headline, for conclusions.
- **Single seed, single run.** No confidence intervals; small differences between models should not be over-read.
- **Policy evaluated on training engines** with out-of-fold scores, because test engines stop before failure. One removal decision per engine; no spares, scheduling or shop capacity. The best fixed interval is tuned on the engines it is scored on.
- **Literature numbers are unverified** (see above).
- **Cox covariates are early-life only**; held-out C-index is near chance for FD001/FD002. Alarm counts are constructed from a threshold rule, not logged faults.
- **Docker and CI were not run on the development Mac** (no Docker daemon, GitHub Actions not triggered); they are written but unverified. The serving path was tested with synthetic model bundles in the test suite, and the API reproduced the P2 last-cycle RMSE on FD001 and FD004 on real models in the earlier serving phase. The classifier bundle written by `make p3` has been tested on synthetic data only; its end-to-end run on the real data was not repeated for this documentation step.
- The RBF SVM is trained on a random subsample (at most 6000 rows) and is not like-for-like with the other classifiers.

See [`docs/model_card.md`](docs/model_card.md) and [`docs/eu_ai_act.md`](docs/eu_ai_act.md) for intended use, safety notes and the regulatory reasoning (not legal advice).

## Kurzfassung auf Deutsch

Dieses Projekt zeigt eine vollständige Predictive-Maintenance-Pipeline für Flugzeugtriebwerke auf Basis der NASA-C-MAPSS-Simulationsdaten: Restlebensdauer-Regression (bestes Modell: GRU, RMSE 10,7 bis 13,9 Zyklen auf den offiziellen Testdaten), Überlebensanalyse (Kaplan-Meier, Cox), ein Klassifikator für „Ausfall innerhalb von 30 Zyklen" mit kostenbasiertem Schwellenwert sowie eine Simulation von Wartungsstrategien. Mit angenommenen Kosten (20.000 EUR geplante Wartung, 250.000 EUR ungeplanter Ausfall, 150 EUR je verschenktem Zyklus) kostet die modellgestützte Strategie 23.124 EUR je Triebwerk gegenüber 250.000 EUR bei Betrieb bis zum Ausfall und 35.301 EUR bei bestem festem Wartungsintervall. Die Ergebnisse stammen aus simulierten Daten, mit nur einem Zufallsstartwert und mit angenommenen Kosten; sie belegen keine Einsparungen in einer realen Flotte. Die Literaturwerte sind nicht überprüft. Docker und CI wurden nicht ausgeführt. Der Dienst (FastAPI, Streamlit) wird über `make serve` und `make dashboard` gestartet. Eine Einordnung nach EU-KI-Verordnung (keine Rechtsberatung) steht in `docs/eu_ai_act.md`, die Modellkarte in `docs/model_card.md`.
