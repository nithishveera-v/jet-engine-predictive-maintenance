# Model Card: turbofan-pdm

Author: _placeholder_ · Version 0.1.0 · License MIT · Source of every number: `reports/results_p2.md`, `reports/results_p3.md`, `reports/drift.md` (single run, seed 42).

## Intended use

- **Intended:** a portfolio and research demonstration of predictive-maintenance modelling on simulated turbofan data, and a template for decision *support*: estimating remaining useful life (RUL), flagging engines likely to fail within 30 cycles, and comparing maintenance policies under stated cost assumptions.
- **Not intended:** any real maintenance, airworthiness or safety decision. The models are trained on NASA C-MAPSS simulation data, not on fleet data, and have not been validated against any operator, engine type or regulatory standard.

## Models

| model | task | selection |
| --- | --- | --- |
| naive_mean, Lasso, Ridge, Random Forest, HistGradientBoosting, GRU (PyTorch, window 30) | RUL regression, target capped at 125 cycles | GroupKFold (5 folds, grouped by engine) RMSE; the GRU wins in all four subsets |
| Logistic regression, RBF SVM, Random Forest | classify "fails within 30 cycles" | out-of-fold PR-AUC; threshold minimises an explicit cost on out-of-fold scores |
| Kaplan-Meier, Cox proportional hazards | survival analysis (analysis, not served) | n/a |
| Poisson, negative binomial | fleet alarm counts (analysis, not served) | pre-set rule: LR test and AIC |

The API serves the cross-validated best RUL model and the best-PR-AUC classifier per subset.

## Data

NASA C-MAPSS turbofan degradation simulation, subsets FD001–FD004 (1 or 6 operating conditions, 1 or 2 fault modes; 100 / 260 / 100 / 249 training engines and 100 / 259 / 100 / 248 test engines). The raw files are downloaded by `scripts/download_data.py` with SHA-256 verification and are never committed. Test engines stop before failure; true RUL comes from the NASA `RUL_FDxxx` files. All fitted preprocessing (flat-sensor removal, per-regime normalisation, rolling features) is fitted on training folds only.

## Metrics

RUL, official test sets, last cycle per engine (RMSE in cycles):

| model | FD001 | FD002 | FD003 | FD004 |
| --- | --- | --- | --- | --- |
| GRU (selected) | 13.93 | 13.41 | 10.69 | 13.10 |
| HistGradientBoosting | 16.86 | 15.29 | 15.42 | 16.82 |
| naive_mean | 41.94 | 44.93 | 43.70 | 45.57 |

NASA asymmetric score of the GRU: 464.86 / 862.38 / 306.61 / 943.42. Uncapped-RUL RMSE is higher (GRU: 15.02 / 25.76 / 12.35 / 25.83), because the 125-cycle cap hides error at long horizons.

Classifier, official test set, last cycle per engine (best-PR-AUC model per subset): recall 1.000 / 1.000 / 1.000 / 0.981 and precision 0.833 / 0.709 / 0.833 / 0.703 for FD001–FD004 (positives 25 / 61 / 20 / 53). Over all test cycles precision is lower (0.441–0.600 for the best-PR-AUC models) because positives are rare (2–3 percent) in truncated test trajectories. The cost threshold deliberately favours recall (a miss is assumed about 10x costlier than a false alarm).

Maintenance policy: see the README table (EUR 23,124 per engine model-driven vs EUR 250,000 run-to-failure vs EUR 35,301 best fixed interval; assumed costs; simulated engines).

## Limitations

- Simulated data; real engines have different failure physics, maintenance history, sensor faults and data quality.
- Euro results depend on three assumed costs; the sensitivity analysis is the evidence, not the headline.
- Single seed and run; no confidence intervals. One engine moves last-cycle recall by several points.
- Test-set prevalence (2–3 percent of cycles) differs from training prevalence (about 15 percent); precision at a fixed threshold is therefore lower on test.
- Fewer than 30 cycles of history degrades the GRU (it pads the front); the API returns a warning.
- Train-vs-test sensor drift is flagged for 14 of 24 features in FD001 (partly by construction: truncated test trajectories). The service has no automatic drift gate.
- The Cox model uses early-life covariates only and is near chance on held-out FD001/FD002 (C-index 0.52 / 0.53). Alarm counts are constructed, not logged faults.
- Literature comparison numbers are reported from memory and not verified.

## Ethical, safety and misuse notes

- **Human in the loop.** Outputs are advisory. A qualified maintenance engineer must make and own any removal or release decision; the models must not release an aircraft or defer an inspection.
- **False negatives are the safety-relevant error.** The cost-based threshold favours recall, which raises false alarms (extra planned visits) instead of missed failures; this trade-off follows from assumed costs and must be re-derived with operator figures.
- **Automation bias.** Show the risk score and model name (the API returns both) rather than a bare flag, and keep the RUL cap of 125 in mind: values near the cap mean "not close to failure", not a precise lifetime.
- **No personal data** is processed. The data describe simulated machines.
- **Distribution shift.** Re-fit and re-validate on operator data before any use beyond a demonstration; monitor drift (`make drift`).
- **Misuse.** Presenting the simulated savings as expected real-world savings would be misleading.
