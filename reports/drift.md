# Data drift report: train vs. test sensor distributions

Two-sample Kolmogorov-Smirnov test per operating setting and sensor, official C-MAPSS train vs. test rows. Drifted = p < 0.05/24 (Bonferroni) and KS statistic >= 0.1 (effect-size floor chosen here, not a standard). Caveat: test engines are truncated before failure, so they cover earlier life stages than the run-to-failure train engines. Some shift is expected by construction and is not by itself evidence of a sensor or model problem. Constant (flat) sensors have zero variance and show KS = 0.

## FD001: 14 of 24 features drifted

| feature | KS stat | p-value | mean train | mean test | drifted |
| --- | --- | --- | --- | --- | --- |
| sensor_11 | 0.211 | 9.43e-313 | 47.541 | 47.416 | YES |
| sensor_4 | 0.211 | 2.33e-312 | 1408.934 | 1404.735 | YES |
| sensor_12 | 0.199 | 1.52e-279 | 521.413 | 521.748 | YES |
| sensor_7 | 0.195 | 1.03e-266 | 553.368 | 553.758 | YES |
| sensor_15 | 0.194 | 3.16e-265 | 8.442 | 8.426 | YES |
| sensor_21 | 0.193 | 5.25e-263 | 23.290 | 23.336 | YES |
| sensor_20 | 0.185 | 9.15e-240 | 38.816 | 38.893 | YES |
| sensor_17 | 0.181 | 2.36e-230 | 393.211 | 392.572 | YES |
| sensor_2 | 0.179 | 4.25e-226 | 642.681 | 642.475 | YES |
| sensor_3 | 0.168 | 1.40e-197 | 1590.523 | 1588.099 | YES |
| sensor_13 | 0.156 | 1.16e-171 | 2388.096 | 2388.071 | YES |
| sensor_8 | 0.156 | 2.61e-171 | 2388.097 | 2388.071 | YES |
| sensor_9 | 0.135 | 1.97e-128 | 9065.243 | 9058.407 | YES |
| sensor_14 | 0.116 | 1.05e-93 | 8143.753 | 8138.948 | YES |
| sensor_6 | 0.010 | 3.66e-01 | 21.610 | 21.610 | no |
| op_setting_1 | 0.006 | 8.98e-01 | -0.000 | -0.000 | no |
| op_setting_2 | 0.004 | 9.99e-01 | 0.000 | 0.000 | no |
| op_setting_3 | 0.000 | 1.00e+00 | 100.000 | 100.000 | no |
| sensor_1 | 0.000 | 1.00e+00 | 518.670 | 518.670 | no |
| sensor_5 | 0.000 | 1.00e+00 | 14.620 | 14.620 | no |
| sensor_10 | 0.000 | 1.00e+00 | 1.300 | 1.300 | no |
| sensor_16 | 0.000 | 1.00e+00 | 0.030 | 0.030 | no |
| sensor_18 | 0.000 | 1.00e+00 | 2388.000 | 2388.000 | no |
| sensor_19 | 0.000 | 1.00e+00 | 100.000 | 100.000 | no |

## FD002: 0 of 24 features drifted

| feature | KS stat | p-value | mean train | mean test | drifted |
| --- | --- | --- | --- | --- | --- |
| sensor_13 | 0.096 | 1.46e-166 | 2334.557 | 2334.697 | no |
| sensor_4 | 0.054 | 2.38e-53 | 1205.442 | 1203.087 | no |
| sensor_11 | 0.054 | 2.64e-53 | 42.985 | 42.910 | no |
| sensor_15 | 0.040 | 4.89e-30 | 9.330 | 9.315 | no |
| sensor_14 | 0.033 | 1.59e-20 | 8066.598 | 8063.639 | no |
| sensor_17 | 0.030 | 7.01e-17 | 348.310 | 347.939 | no |
| sensor_2 | 0.029 | 1.16e-15 | 579.672 | 579.592 | no |
| sensor_3 | 0.028 | 2.08e-14 | 1419.971 | 1418.562 | no |
| sensor_9 | 0.028 | 2.82e-14 | 8525.201 | 8521.509 | no |
| sensor_8 | 0.025 | 1.12e-11 | 2228.879 | 2229.055 | no |
| sensor_7 | 0.023 | 2.51e-10 | 282.607 | 283.078 | no |
| sensor_12 | 0.023 | 2.67e-10 | 266.069 | 266.499 | no |
| sensor_21 | 0.021 | 4.33e-08 | 12.473 | 12.504 | no |
| sensor_6 | 0.021 | 4.43e-08 | 11.601 | 11.611 | no |
| sensor_20 | 0.021 | 4.88e-08 | 20.789 | 20.839 | no |
| sensor_16 | 0.018 | 1.31e-06 | 0.023 | 0.023 | no |
| sensor_10 | 0.013 | 2.88e-03 | 1.095 | 1.095 | no |
| op_setting_2 | 0.005 | 5.88e-01 | 0.572 | 0.571 | no |
| op_setting_1 | 0.003 | 9.89e-01 | 23.998 | 23.975 | no |
| sensor_1 | 0.002 | 1.00e+00 | 472.910 | 472.930 | no |
| sensor_5 | 0.002 | 1.00e+00 | 8.032 | 8.039 | no |
| sensor_18 | 0.002 | 1.00e+00 | 2228.806 | 2229.025 | no |
| op_setting_3 | 0.001 | 1.00e+00 | 94.046 | 94.067 | no |
| sensor_19 | 0.001 | 1.00e+00 | 97.757 | 97.765 | no |

## FD003: 9 of 24 features drifted

| feature | KS stat | p-value | mean train | mean test | drifted |
| --- | --- | --- | --- | --- | --- |
| sensor_9 | 0.191 | 1.52e-317 | 9064.111 | 9056.274 | YES |
| sensor_14 | 0.177 | 4.31e-271 | 8144.203 | 8138.327 | YES |
| sensor_11 | 0.169 | 2.26e-248 | 47.416 | 47.291 | YES |
| sensor_4 | 0.167 | 4.55e-243 | 1404.471 | 1400.568 | YES |
| sensor_17 | 0.155 | 1.39e-209 | 392.567 | 391.900 | YES |
| sensor_3 | 0.154 | 3.00e-206 | 1588.079 | 1585.608 | YES |
| sensor_8 | 0.151 | 2.85e-197 | 2388.072 | 2388.021 | YES |
| sensor_13 | 0.148 | 6.39e-191 | 2388.072 | 2388.021 | YES |
| sensor_2 | 0.148 | 1.56e-190 | 642.458 | 642.268 | YES |
| sensor_15 | 0.099 | 2.10e-85 | 8.396 | 8.395 | no |
| sensor_20 | 0.088 | 4.88e-67 | 38.989 | 38.997 | no |
| sensor_21 | 0.087 | 1.29e-65 | 23.393 | 23.399 | no |
| sensor_7 | 0.082 | 4.31e-59 | 555.144 | 554.555 | no |
| sensor_12 | 0.081 | 1.30e-57 | 523.051 | 522.467 | no |
| sensor_6 | 0.071 | 2.26e-44 | 21.596 | 21.594 | no |
| sensor_10 | 0.071 | 8.51e-44 | 1.301 | 1.300 | no |
| op_setting_2 | 0.011 | 1.72e-01 | 0.000 | -0.000 | no |
| op_setting_1 | 0.007 | 6.94e-01 | -0.000 | -0.000 | no |
| op_setting_3 | 0.000 | 1.00e+00 | 100.000 | 100.000 | no |
| sensor_1 | 0.000 | 1.00e+00 | 518.670 | 518.670 | no |
| sensor_5 | 0.000 | 1.00e+00 | 14.620 | 14.620 | no |
| sensor_16 | 0.000 | 1.00e+00 | 0.030 | 0.030 | no |
| sensor_18 | 0.000 | 1.00e+00 | 2388.000 | 2388.000 | no |
| sensor_19 | 0.000 | 1.00e+00 | 100.000 | 100.000 | no |

## FD004: 1 of 24 features drifted

| feature | KS stat | p-value | mean train | mean test | drifted |
| --- | --- | --- | --- | --- | --- |
| sensor_13 | 0.135 | 0.00e+00 | 2334.428 | 2334.733 | YES |
| sensor_11 | 0.077 | 3.03e-126 | 42.875 | 42.738 | no |
| sensor_4 | 0.075 | 2.55e-120 | 1201.915 | 1197.321 | no |
| sensor_14 | 0.059 | 7.50e-75 | 8067.812 | 8063.207 | no |
| sensor_17 | 0.045 | 1.14e-44 | 347.760 | 346.976 | no |
| sensor_3 | 0.045 | 2.24e-44 | 1417.897 | 1414.952 | no |
| sensor_9 | 0.041 | 3.27e-37 | 8524.673 | 8517.234 | no |
| sensor_2 | 0.035 | 2.03e-26 | 579.420 | 579.069 | no |
| sensor_15 | 0.035 | 2.90e-26 | 9.286 | 9.285 | no |
| sensor_8 | 0.032 | 2.54e-22 | 2228.686 | 2228.569 | no |
| sensor_6 | 0.027 | 7.98e-16 | 11.589 | 11.545 | no |
| sensor_10 | 0.023 | 8.55e-12 | 1.096 | 1.094 | no |
| sensor_16 | 0.022 | 4.12e-11 | 0.023 | 0.023 | no |
| sensor_12 | 0.019 | 2.24e-08 | 266.736 | 265.414 | no |
| sensor_7 | 0.018 | 2.21e-07 | 283.329 | 281.946 | no |
| sensor_21 | 0.013 | 6.68e-04 | 12.519 | 12.480 | no |
| sensor_20 | 0.012 | 1.26e-03 | 20.864 | 20.799 | no |
| op_setting_1 | 0.006 | 3.84e-01 | 24.000 | 24.115 | no |
| op_setting_2 | 0.006 | 4.36e-01 | 0.571 | 0.575 | no |
| sensor_5 | 0.004 | 7.09e-01 | 8.032 | 8.003 | no |
| sensor_1 | 0.004 | 8.39e-01 | 472.882 | 472.712 | no |
| sensor_18 | 0.004 | 8.39e-01 | 2228.613 | 2228.560 | no |
| op_setting_3 | 0.001 | 1.00e+00 | 94.032 | 94.073 | no |
| sensor_19 | 0.001 | 1.00e+00 | 97.751 | 97.767 | no |

