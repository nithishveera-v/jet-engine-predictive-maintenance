# Phase P1 Exploratory Data Analysis & Operating-Regime Clustering

Generated reproducibly via `scripts/run_eda.py` using `configs/default.yaml`.

## 1. Dataset Inventory & Validation

All 4 NASA C-MAPSS subsets (`FD001`–`FD004`) passed Pandera schema checks, missing/infinite value checks, consecutive cycle continuity (`1..T`), and piecewise-linear RUL capping (`RUL_cap = 125` cycles).

| subset | op_conditions | fault_modes | train_units | train_rows | test_units | test_rows | min_life | median_life | max_life | test_rul_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FD001 | 1 | 1 | 100 | 20631 | 100 | 13096 | 128 | 199 | 362 | 75.5200 |
| FD002 | 6 | 1 | 260 | 53759 | 259 | 33991 | 128 | 199 | 378 | 81.1853 |
| FD003 | 1 | 2 | 100 | 24720 | 100 | 16596 | 145 | 220 | 525 | 75.3200 |
| FD004 | 6 | 2 | 249 | 61249 | 248 | 41214 | 128 | 234 | 543 | 86.5524 |

![Engine Lifetimes and Piecewise RUL](figures/01_rul_and_lifetimes.png)

## 2. Flat-Sensor Screening & Dimensionality (PCA)

In single-regime subsets (`FD001`, `FD003`), sensors that remain constant at sea-level static conditions are flagged immediately by raw variance screening. In multi-regime subsets (`FD002`, `FD004`), flight-condition changes induce variance across all sensors globally, masking sensors that are actually constant *within* every operating regime.

| subset | raw_flat_count | raw_flat_sensors | within_regime_flat_sensors | pca_raw_n95 | pca_norm_n95 |
| --- | --- | --- | --- | --- | --- |
| FD001 | 6 | sensor_1, sensor_5, sensor_10, sensor_16, sensor_18, sensor_19 | N/A (single regime) | 10 | 10 |
| FD002 | 0 | None | sensor_1, sensor_5, sensor_18, sensor_19 | 2 | 13 |
| FD003 | 5 | sensor_1, sensor_5, sensor_16, sensor_18, sensor_19 | N/A (single regime) | 8 | 8 |
| FD004 | 0 | None | sensor_1, sensor_5, sensor_18, sensor_19 | 2 | 11 |

![FD001 Degradation Trends](figures/02_sensor_trends_fd001.png)

### Collinearity & Correlation with RUL (FD001)

High-collinearity pairs (`|r| >= 0.98`) on FD001:

_No pairs exceeded threshold._

![FD001 Correlation Heatmap](figures/03_correlation_heatmap_fd001.png)

### PCA Variance Explained

Notice how raw `FD002`/`FD004` variance is dominated by the 6 flight operating regimes (only 2 PCs needed before normalization), whereas per-regime normalization removes flight-mode offsets and spreads variance across degradation modes.

| subset | pc1_raw_var | n95_raw | pc1_norm_var | n95_norm |
| --- | --- | --- | --- | --- |
| FD001 | 0.6018 | 10 | nan | 10 |
| FD002 | 0.8043 | 2 | 0.4051 | 13 |
| FD003 | 0.4655 | 8 | nan | 8 |
| FD004 | 0.8044 | 2 | 0.4206 | 11 |

![PCA Variance Explained](figures/04_pca_variance.png)

## 3. Operating-Regime Clustering (K-Means vs. DBSCAN) & Normalization

Flight conditions (`op_setting_1`, `op_setting_2`, `op_setting_3`) in `FD002` and `FD004` form 6 well-separated operating regimes. Both K-Means (`k=6`) and DBSCAN independently recover the 6 regimes with near-perfect agreement (Adjusted Rand Index ~ 1.0).

| subset | kmeans_best_sil_k | kmeans_k6_silhouette | kmeans_k6_dbi | dbscan_clusters | dbscan_noise_pct | dbscan_ari_vs_kmeans | norm_max_abs_mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FD002 | 6 | 0.9971 | 0.0045 | 6 | 0.0000 | 1.0000 | 0.0000 |
| FD004 | 6 | 0.9971 | 0.0045 | 6 | 0.0000 | 1.0000 | 0.0000 |

### K-Means Sweep (`FD002`)

| k | inertia | silhouette | davies_bouldin |
| --- | --- | --- | --- |
| 2.0000 | 71267.1151 | 0.6186 | 0.6091 |
| 3.0000 | 16998.2963 | 0.8018 | 0.3121 |
| 4.0000 | 5613.7910 | 0.8514 | 0.2199 |
| 5.0000 | 1133.9468 | 0.9300 | 0.1072 |
| 6.0000 | 0.2350 | 0.9971 | 0.0045 |
| 7.0000 | 0.1876 | 0.9337 | 0.1126 |
| 8.0000 | 0.1573 | 0.8966 | 0.1939 |

### K-Means Sweep (`FD004`)

| k | inertia | silhouette | davies_bouldin |
| --- | --- | --- | --- |
| 2.0000 | 80992.6078 | 0.6157 | 0.6086 |
| 3.0000 | 19153.5911 | 0.8019 | 0.3099 |
| 4.0000 | 6390.2631 | 0.8503 | 0.2197 |
| 5.0000 | 1288.5203 | 0.9301 | 0.1071 |
| 6.0000 | 0.2669 | 0.9971 | 0.0045 |
| 7.0000 | 0.2123 | 0.9367 | 0.1131 |
| 8.0000 | 0.1788 | 0.9011 | 0.1938 |

![Regime Clustering FD002 and FD004](figures/05_regime_clustering_fd002_fd004.png)

### Per-Regime Sensor Normalization Verification

Applying a `StandardScaler` fit per discovered regime centers each regime at zero mean and unit variance, exposing monotonic degradation trends otherwise buried under altitude/Mach jumps:

![Per-Regime Normalization Effect](figures/06_regime_normalization_effect.png)

## 4. Key Engineering Takeaways for Phase P2

1. **Drop zero-information sensors cleanly per subset**: Drop raw flat sensors `sensor_1, sensor_5, sensor_10, sensor_16, sensor_18, sensor_19` on `FD001` and `sensor_1, sensor_5, sensor_16, sensor_18, sensor_19` on `FD003`; drop within-regime flat sensors `sensor_1, sensor_5, sensor_18, sensor_19` on `FD002`/`FD004` (and inspect `sensor_6` on `FD001`, which is near-constant with only 2 discrete values).
2. **Mandatory per-regime normalization on `FD002`/`FD004`**: Raw sensor scaling mixes flight condition variance with degradation; per-regime z-scoring (`RegimeNormalizer`) must be fitted on training data only to prevent data leakage.
3. **Target shaping**: Piecewise-linear `RUL_cap = 125` avoids penalizing models on healthy early-life cycles where sensor readings show no degradation trend.
