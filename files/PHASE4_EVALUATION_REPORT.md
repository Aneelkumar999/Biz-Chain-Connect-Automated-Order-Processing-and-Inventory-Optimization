# Phase 4.1 Paired Evaluation Report (SKU-Clustered)

- **Holdout Period:** `2018-06-23` to `2018-08-24` (63 continuous days × 53 SKUs × 3 seeds = 159 paired episodes/policy; aggregated to **n = 53 SKU-level paired means**)
- **Statistical Method:** Paired SKU-cluster bootstrap (10,000 replicates, seed=42) + Wilcoxon signed-rank test ($n=53$) + Holm–Bonferroni correction

## Deterministic Lead-Time Holdout Summary (n = 53 SKU Clusters)
| policy                        |   unit_fill_rate_pct_mean |   cycle_service_level_pct_mean |   stockouts_per_month_mean |   inventory_turnover_mean |   monthly_holding_cost_mean |   total_inventory_cost_mean |   total_reward_mean |
|:------------------------------|--------------------------:|-------------------------------:|---------------------------:|--------------------------:|----------------------------:|----------------------------:|--------------------:|
| (s, S) Policy                 |                   86.648  |                        87.3315 |                     3.8005 |                    8.8475 |                     422.531 |                     4699.26 |            -4481.96 |
| DDQN 4D Ablation (LT-Trained) |                   95.1056 |                        93.0917 |                     2.0725 |                    6.7954 |                    1789.35  |                     6256.38 |            -6012.81 |
| DDQN Baseline (4D)            |                   86.2154 |                        87.062  |                     3.8814 |                    8.336  |                     863.618 |                     5564.54 |            -5346.01 |
| Lead-Time DDQN (8D)           |                   87.2247 |                        85.8041 |                     4.2588 |                   17.9453 |                     359.227 |                     4920.1  |            -4709.87 |
| ROP_Matched_Action            |                   94.0062 |                        92.7623 |                     2.1713 |                    9.0176 |                     482.222 |                     3620.84 |            -3379.46 |
| Rule-Based ROP                |                   94.2102 |                        92.6425 |                     2.2073 |                    7.6683 |                     535.231 |                     3634.36 |            -3391.02 |
| SS_Matched_Action             |                   86.1462 |                        86.9023 |                     3.9293 |                   10.431  |                     372.06  |                     4746.42 |            -4532.18 |

## Primary Metric Paired Statistical Tests (Holm-Adjusted, n = 53)
| comparison                                           | metric               |   mean_diff |   boot_ci95_low |   boot_ci95_high |   wilcoxon_pvalue_raw |   wilcoxon_pvalue_holm |   cohens_dz | significant_holm_p05   |
|:-----------------------------------------------------|:---------------------|------------:|----------------:|-----------------:|----------------------:|-----------------------:|------------:|:-----------------------|
| Lead-Time DDQN (8D) vs DDQN Baseline (4D)            | unit_fill_rate_pct   |      1.0093 |         -1.1616 |           3.057  |           0.166749    |            0.333498    |      0.1298 | False                  |
| Lead-Time DDQN (8D) vs Rule-Based ROP                | unit_fill_rate_pct   |     -6.9855 |         -9.0364 |          -5.0862 |           7.81972e-08 |            2.34592e-07 |     -0.9299 | True                   |
| Lead-Time DDQN (8D) vs (s, S) Policy                 | unit_fill_rate_pct   |      0.5767 |         -2.2848 |           3.6529 |           0.672086    |            0.672086    |      0.052  | False                  |
| DDQN Baseline (4D) vs Rule-Based ROP                 | unit_fill_rate_pct   |     -7.9948 |         -9.5953 |          -6.3861 |           3.76312e-09 |            2.25787e-08 |     -1.3409 | True                   |
| Lead-Time DDQN (8D) vs ROP_Matched_Action            | unit_fill_rate_pct   |     -6.7815 |         -8.7899 |          -4.934  |           4.376e-08   |            1.7504e-07  |     -0.9364 | True                   |
| Lead-Time DDQN (8D) vs DDQN 4D Ablation (LT-Trained) | unit_fill_rate_pct   |     -7.8809 |         -9.9644 |          -5.9741 |           1.64741e-08 |            8.23704e-08 |     -1.0595 | True                   |
| Lead-Time DDQN (8D) vs DDQN Baseline (4D)            | total_inventory_cost |   -644.44   |      -1253.68   |         100.733  |           3.36096e-05 |            0.000100829 |     -0.2498 | True                   |
| Lead-Time DDQN (8D) vs Rule-Based ROP                | total_inventory_cost |   1285.74   |        560.944  |        2182.95   |           1.43446e-05 |            5.73785e-05 |      0.4154 | True                   |
| Lead-Time DDQN (8D) vs (s, S) Policy                 | total_inventory_cost |    220.837  |       -394.192  |         862.679  |           0.129022    |            0.129022    |      0.093  | False                  |
| DDQN Baseline (4D) vs Rule-Based ROP                 | total_inventory_cost |   1930.18   |       1571.18   |        2308.47   |           2.67644e-10 |            1.60587e-09 |      1.4046 | True                   |
| Lead-Time DDQN (8D) vs ROP_Matched_Action            | total_inventory_cost |   1299.26   |        601.889  |        2165.09   |           1.58616e-06 |            7.93078e-06 |      0.4412 | True                   |
| Lead-Time DDQN (8D) vs DDQN 4D Ablation (LT-Trained) | total_inventory_cost |  -1336.28   |      -2340.58   |        -132.5    |           0.000755847 |            0.00151169  |     -0.3218 | True                   |
| Lead-Time DDQN (8D) vs DDQN Baseline (4D)            | total_reward         |    636.145  |       -124.058  |        1259.09   |           3.77294e-05 |            0.000113188 |      0.2423 | True                   |
| Lead-Time DDQN (8D) vs Rule-Based ROP                | total_reward         |  -1318.85   |      -2242.14   |        -576.303  |           1.13454e-05 |            4.53817e-05 |     -0.4173 | True                   |
| Lead-Time DDQN (8D) vs (s, S) Policy                 | total_reward         |   -227.912  |       -903.102  |         393.129  |           0.118998    |            0.118998    |     -0.0939 | False                  |
| DDQN Baseline (4D) vs Rule-Based ROP                 | total_reward         |  -1954.99   |      -2342.33   |       -1597.52   |           2.67644e-10 |            1.60587e-09 |     -1.3917 | True                   |
| Lead-Time DDQN (8D) vs ROP_Matched_Action            | total_reward         |  -1330.41   |      -2208      |        -611.546  |           1.35963e-06 |            6.79816e-06 |     -0.4424 | True                   |
| Lead-Time DDQN (8D) vs DDQN 4D Ablation (LT-Trained) | total_reward         |   1302.94   |         93.9207 |        2309.68   |           0.000886684 |            0.00177337  |      0.3091 | True                   |