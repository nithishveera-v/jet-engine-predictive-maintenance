# Phase P2 Results — Remaining Useful Life (RUL) Regression

Evaluated strictly on the **last observed cycle** of every engine in the official NASA test sets (`test_FD001`–`test_FD004`) against ground-truth `RUL_FD001`–`RUL_FD004` (piecewise-linear cap = 125 cycles). All preprocessing, regime normalization, and rolling statistics were fitted exclusively on training folds.

## 1. Model × Subset Test Results (Capped RUL = 125)

| model | FD001_RMSE | FD001_NASA | FD002_RMSE | FD002_NASA | FD003_RMSE | FD003_NASA | FD004_RMSE | FD004_NASA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| naive_mean | 41.94 | 33354.47 | 44.93 | 115589.85 | 43.70 | 57686.92 | 45.57 | 164680.71 |
| lasso | 18.91 | 686.98 | 17.46 | 1288.61 | 18.83 | 853.59 | 21.14 | 2388.72 |
| ridge | 18.86 | 685.05 | 17.61 | 1312.19 | 18.65 | 815.13 | 21.05 | 2374.71 |
| random_forest | 16.77 | 594.33 | 15.35 | 1204.94 | 17.20 | 985.31 | 17.95 | 1909.69 |
| hist_gbr | 16.86 | 506.37 | 15.29 | 1043.11 | 15.42 | 475.20 | 16.82 | 1576.24 |
| gru_rnn | 13.93 | 464.86 | 13.41 | 862.38 | 10.69 | 306.61 | 13.10 | 943.42 |

### Best Test RMSE per Subset & CV Selection Check

| subset | model | cv_rmse | test_rmse | test_nasa_score | cv_selected |
| --- | --- | --- | --- | --- | --- |
| FD001 | gru_rnn | 12.30 | 13.93 | 464.86 | YES |
| FD002 | gru_rnn | 14.10 | 13.41 | 862.38 | YES |
| FD003 | gru_rnn | 10.74 | 10.69 | 306.61 | YES |
| FD004 | gru_rnn | 12.05 | 13.10 | 943.42 | YES |

### Detailed Metrics (Including GroupKFold CV & Uncapped RUL RMSE)

| subset | model | cv_rmse | test_rmse | test_mae | test_nasa_score | test_rmse_uncapped | cv_selected |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FD001 | naive_mean | 41.67 | 41.94 | 34.83 | 33354.47 | 43.07 |  |
| FD001 | lasso | 17.70 | 18.91 | 14.30 | 686.98 | 20.10 |  |
| FD001 | ridge | 17.61 | 18.86 | 14.18 | 685.05 | 19.98 |  |
| FD001 | random_forest | 16.33 | 16.77 | 11.94 | 594.33 | 17.94 |  |
| FD001 | hist_gbr | 15.95 | 16.86 | 12.27 | 506.37 | 18.16 |  |
| FD001 | gru_rnn | 12.30 | 13.93 | 9.69 | 464.86 | 15.02 | YES |
| FD002 | naive_mean | 41.67 | 44.93 | 38.14 | 115589.85 | 54.08 |  |
| FD002 | lasso | 18.67 | 17.46 | 14.11 | 1288.61 | 29.64 |  |
| FD002 | ridge | 18.61 | 17.61 | 14.14 | 1312.19 | 29.70 |  |
| FD002 | random_forest | 16.94 | 15.35 | 11.79 | 1204.94 | 27.59 |  |
| FD002 | hist_gbr | 16.20 | 15.29 | 11.45 | 1043.11 | 27.27 |  |
| FD002 | gru_rnn | 14.10 | 13.41 | 9.74 | 862.38 | 25.76 | YES |
| FD003 | naive_mean | 40.63 | 43.70 | 36.44 | 57686.92 | 45.07 |  |
| FD003 | lasso | 17.23 | 18.83 | 14.82 | 853.59 | 20.23 |  |
| FD003 | ridge | 17.16 | 18.65 | 14.76 | 815.13 | 20.06 |  |
| FD003 | random_forest | 14.79 | 17.20 | 12.53 | 985.31 | 18.50 |  |
| FD003 | hist_gbr | 13.88 | 15.42 | 11.08 | 475.20 | 16.89 |  |
| FD003 | gru_rnn | 10.74 | 10.69 | 7.05 | 306.61 | 12.35 | YES |
| FD004 | naive_mean | 40.66 | 45.57 | 38.06 | 164680.71 | 54.90 |  |
| FD004 | lasso | 18.42 | 21.14 | 16.77 | 2388.72 | 32.24 |  |
| FD004 | ridge | 18.37 | 21.05 | 16.62 | 2374.71 | 32.16 |  |
| FD004 | random_forest | 16.14 | 17.95 | 13.28 | 1909.69 | 29.17 |  |
| FD004 | hist_gbr | 15.66 | 16.82 | 11.77 | 1576.24 | 28.03 |  |
| FD004 | gru_rnn | 12.05 | 13.10 | 8.72 | 943.42 | 25.83 | YES |

## 2. Published Literature Comparison (`FD001`)

**Reported in literature, not verified here.** Figures below were written down from memory of the cited papers and were **not checked against the PDFs**; they may be wrong. Protocols (RUL cap, window, preprocessing) differ between papers, so treat them as context, not a like-for-like benchmark. Our GRU is a single run with a single seed.

| source | rmse_fd001 | nasa_fd001 | status |
| --- | --- | --- | --- |
| Zheng et al. (2017), IEEE ICPHM — Deep LSTM (RUL cap 130) | 16.14 | 338.0 | reported in literature, not verified here |
| Li et al. (2018), Reliab. Eng. Syst. Saf. — Deep CNN (RUL cap 125) | 12.61 | 273.7 | reported in literature, not verified here |

## 3. Diagnostic Plots

![Model Comparison Across Subsets](figures/p2_model_comparison.png)

![Predicted vs True RUL](figures/p2_pred_vs_true.png)

![Error Distribution](figures/p2_error_distribution.png)
