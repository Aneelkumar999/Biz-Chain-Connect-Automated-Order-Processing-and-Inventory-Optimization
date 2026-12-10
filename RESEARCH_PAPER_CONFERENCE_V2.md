# BizChainConnect: A Forecasting-Driven, Lead-Time-Aware Reinforcement Learning Framework for Inventory Optimization

**Authors:** Author Names To Be Added  
**Affiliations:** Institutional Affiliations To Be Added  

---

## Abstract
Retail and e-commerce supply chains face intermittent demand, zero-inflated sales, and multi-day supplier lead times that degrade static replenishment rules. We present **BizChainConnect**, a modular inventory optimization framework integrating leak-free daily demand forecasting with lead-time-aware Double Deep Q-Network (DDQN) reinforcement learning and a persistent simulated purchase-order (PO) pipeline. On a chronological holdout across 53 Olist product categories ($n = 2{,}968$ forecast-origin observations, 7-day purge), Ridge regression ($\text{MAE}=1.2175$, $\text{RMSE}=2.1520$, $R^2=0.9041$) outperformed a 3-seed XGBoost ensemble ($\text{MAE}=1.3353$, $\text{RMSE}=2.5391$, $R^2=0.8664$, $\text{wMAPE}=28.15\%$), which is retained as the modular forecasting interface. For replenishment under supplier lead times ($7$--$19$ days), we extend a canonical 4D DDQN baseline to an 8D Lead-Time DDQN incorporating three in-transit pipeline buckets ($1$--$7$, $8$--$14$, $15+$ days) and evaluate seven policies over 159 paired 63-day holdout episodes ($53$ SKU clusters $\times$ $3$ seeds). Using SKU-clustered statistics with Holm--Bonferroni correction, no single policy dominates all objectives: `ROP_Matched_Action` achieves the highest reward ($-3{,}379.46$ cost units) and lowest total cost ($3{,}620.84$), a lead-time-trained 4D DDQN ablation achieves the highest unit fill rate ($95.11\%$), and the 8D Lead-Time DDQN achieves the highest inventory turnover ($17.95$) and lowest monthly holding cost ($359.23$ cost units/month), reducing holding cost by $80\%$ relative to the 4D ablation ($1{,}789.35$) at a $7.88$ percentage-point fill-rate trade-off. Finally, we demonstrate end-to-end PO lifecycle persistence, idempotent API execution, and atomic inventory updates in an isolated SQLite environment.

**Keywords:** Inventory Optimization, Demand Forecasting, Double Deep Q-Network, Supplier Lead Time, Reinforcement Learning, Purchase-Order Pipeline.

---

## 1. Introduction
Managing multi-SKU retail inventory requires balancing service availability against holding overhead under intermittent demand and delayed supplier deliveries [1, 2]. Classical heuristics such as Reorder Point (ROP) and $(s,S)$ policies rely on stationary demand assumptions, whereas forecasting-only machine learning pipelines omit sequential order-pipeline dynamics.

This work presents **BizChainConnect**, an integrated forecasting, reinforcement learning (RL), and simulated purchase-order (PO) decision-support system. Rather than claiming universal superiority for a single algorithm, we contribute: (1) a leak-free, chronologically purged 27-feature forecasting pipeline with honest baseline benchmarking against Ridge, Random Forest, and Moving Average; (2) a lead-time-aware 8D Double DQN formulation with historical demand replay and an 8D-vs.-4D ablation; (3) a SKU-clustered paired evaluation of seven continuous and action-matched policies across deterministic and variable lead-time regimes; and (4) a database-backed simulated PO lifecycle integrated with FastAPI and Streamlit.

## 2. Dataset, Preprocessing, and Forecasting Methodology
- **Dataset:** Brazilian Olist e-commerce transactions aggregated into $53$ product-category SKUs over $597$ continuous days (`2017-01-05` to `2018-08-24`; `31,641` rows; `44.29%` zero-demand days), paired with SKU-level supplier lead times (`7–19` days, mean `10.19`, std `6.31–10.0`) from `data/lead_times.csv`.
- **Canonical 27-Feature Schema (`src/feature_engineering.py`):** Computed strictly within each SKU using past-only (`<= t-1`) values via `shift(1)`: `sku_id`, `lag_1`, `lag_7`, `lag_14`, `lag_21`, `lag_28`, `roll_3_mean`, `roll_7_mean`, `roll_14_mean`, `roll_28_mean`, `roll_3_std`, `roll_7_std`, `roll_14_std`, `ema_7`, `ema_14`, `ema_28`, `revenue_lag_1`, `price_ratio`, `vol_ratio`, `trend_ratio_7_28`, `diff_7_14`, `diff_1`, `dow_sin`, `dow_cos`, `month`, `day`, `weekend`.
- **Target:** $y_t = \frac{1}{7}\sum_{k=1}^{7} \text{qty}_{t+k}$ (units/day) within each SKU.
- **Purged Chronological Split (`29,786` clean rows):** Train (`2017-02-02 .. 2018-04-20`, `23,479` rows), Validation (`2018-04-28 .. 2018-06-15`, `2,597` rows), Holdout Test (`2018-06-23 .. 2018-08-17`, `2,968` rows $= 53 \times 56$ days).

| Model | MAE | RMSE | $R^2$ | wMAPE (%) | $100 - \text{wMAPE}$ |
|---|---:|---:|---:|---:|---:|
| Moving Average (7d) | 1.3607 | 2.4663 | 0.8740 | 28.68 | 71.32 |
| **Ridge Regression (`alpha=0.1`)** | **1.2175** | **2.1520** | **0.9041** | **25.66** | **74.34** |
| Random Forest (200 trees) | 1.3235 | 2.4621 | 0.8744 | 27.90 | 72.10 |
| XGBoost (`reg:squarederror`, `log1p`) | 1.3353 | 2.5391 | 0.8664 | 28.15 | 71.85 |
| XGBoost (`reg:tweedie`, `p=1.2`) | 1.3552 | 2.5751 | 0.8626 | 28.56 | 71.44 |

*(Historical note: Earlier repository runs reported `98.45%` accuracy and `R²=0.9765` under `target_7 > 12` filtering, random shuffling, and in-sample evaluation; the chronological benchmark above is authoritative.)*

## 3. Reinforcement Learning & Baseline Policies
- **Original Phase 2 DDQN (`ddqn_baseline_v2.pt`):** 4D state $[I_t, \hat{y}_t, \sigma_t, \text{sku\_norm}]$, 0-day lead time, Gaussian demand, 120 episodes.
- **Phase 3 Lead-Time DDQN (`ddqn_leadtime_v1.pt`):** 8D state $[I_t/200, \hat{y}_t/50, \sigma_t/25, Q_{1\text{--}7}/200, Q_{8\text{--}14}/200, Q_{15+}/200, L_{\text{sku}}/30, \text{sku\_norm}]$, contiguous historical replay (`<= 2018-04-20`), capacity $I^{\max}=200$, uncalibrated reward $r_t = 1.0\cdot\text{sales}_t - 0.5\cdot I_t^{\text{end}} - 50.0\cdot\text{unmet}_t$, 150 episodes.
- **4D Ablation (`ddqn_4d_leadtime_ablation_v1.pt`):** Trained in `LeadTimeInventoryEnv` (150 episodes) without transit buckets.
- **Baselines:** Continuous `Rule-Based ROP`, continuous `(s, S)` (Train-only parameters), and discrete `{0,10,20,30,40,50}` quantized `ROP_Matched_Action` and `SS_Matched_Action`.

## 4. Comparative Holdout Evaluation & Statistical Analysis (`63` Days: `2018-06-23 .. 2018-08-24`, $n=53$ SKU Clusters)

### Deterministic Mean Lead Time (`metrics/phase4_policy_comparison.csv`)
| Policy | Unit Fill Rate (%) | Cycle Service Level (%) | Stockouts/mo | Turnover | Monthly Holding (cost units) | Total Cost (cost units) | Total Reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rule-Based ROP (Cont.) | 94.21 | 92.64 | 2.21 | 7.67 | 535.23 | 3,634.36 | -3,391.02 |
| **ROP_Matched_Action** | 94.01 | 92.76 | 2.17 | 9.02 | 482.22 | **3,620.84** | **-3,379.46** |
| (s, S) Policy (Cont.) | 86.65 | 87.33 | 3.80 | 8.85 | 422.53 | 4,699.26 | -4,481.96 |
| SS_Matched_Action | 86.15 | 86.90 | 3.93 | 10.43 | 372.06 | 4,746.42 | -4,532.18 |
| Original DDQN 4D | 86.22 | 87.06 | 3.88 | 8.34 | 863.62 | 5,564.54 | -5,346.01 |
| **LT-DDQN 4D Ablation** | **95.11** | **93.09** | **2.07** | 6.80 | 1,789.35 | 6,256.38 | -6,012.81 |
| **Lead-Time DDQN (8D)** | 87.22 | 85.80 | 4.26 | **17.95** | **359.23** | 4,920.10 | -4,709.87 |

### Parametric Variable Lead Time (`metrics/phase4_policy_comparison.csv`)
| Policy | Unit Fill Rate (%) | Cycle Service Level (%) | Stockouts/mo | Turnover | Monthly Holding (cost units) | Total Cost (cost units) | Total Reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rule-Based ROP (Cont.) | 90.60 | 90.83 | 2.75 | 6.42 | 539.57 | 4,167.36 | -3,934.50 |
| **ROP_Matched_Action** | 91.59 | 91.63 | 2.51 | 8.28 | 476.04 | **3,865.09** | **-3,628.85** |
| (s, S) Policy (Cont.) | 82.67 | 84.60 | 4.62 | 7.27 | 446.29 | 5,253.25 | -5,046.02 |
| SS_Matched_Action | 83.10 | 85.26 | 4.42 | 9.77 | 384.37 | 4,956.55 | -4,745.99 |
| Original DDQN 4D | 92.44 | 92.52 | 2.24 | 7.96 | 723.14 | 4,378.34 | -4,141.99 |
| **LT-DDQN 4D Ablation** | **96.06** | **95.23** | **1.43** | 6.25 | 1,637.88 | 5,771.00 | -5,524.08 |
| **Lead-Time DDQN (8D)** | 90.22 | 89.31 | 3.21 | **14.22** | **337.04** | 4,509.35 | -4,291.84 |

## 5. Live Simulated PO Pipeline, Limitations & Conclusion
- **Simulated PO Pipeline:** SQLite `purchase_orders` table, idempotent `POST /purchase-orders` (`409` on conflict/capacity), atomic receipt (`POST /purchase-orders/{id}/receive`), zero-day `due_for_delivery_qty` separation before live 8D inference, and Streamlit dashboard integration.
- **Limitations:** Category-level aggregation (53 SKUs), Ridge > XGBoost on chronological point accuracy, parametric Normal lead times, discrete `{0..50}` actions, uncalibrated cost units, and simulated internal POs (no external ERP).

## References
1. Silver, E.A., Pyke, D.F., Thomas, D.J.: *Inventory and Production Management in Supply Chains*. 4th edn. CRC Press (2016).
2. Lee, H.L., Padmanabhan, V., Whang, S.: Information distortion in a supply chain: The bullwhip effect. *Management Science* 43(4), 546–558 (1997).
3. Chen, T., Guestrin, C.: XGBoost: A scalable tree boosting system. *Proc. 22nd ACM SIGKDD*, pp. 785–794 (2016).
4. van Hasselt, H., Guez, A., Silver, D.: Deep reinforcement learning with double Q-learning. *Proc. AAAI*, pp. 2094–2100 (2016).
5. Mnih, V., et al.: Human-level control through deep reinforcement learning. *Nature* 518(7540), 529–533 (2015).
6. Holm, S.: A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6(2), 65–70 (1979).
