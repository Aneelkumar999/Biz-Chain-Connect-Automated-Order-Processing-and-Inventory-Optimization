# Phase 7 Conference Reviewer Questions & Answers (26 Q&As)

## Forecasting (1–5)
1. **Why was XGBoost retained if Ridge performed better (`R²=0.9041` vs `0.8664`)?**
   Ridge achieved lower point error on the 53 aggregated categories because lag/EMA combinations are strongly linear at category scale. We report this honestly and retain XGBoost (`xgb_model_v2.joblib`) as a modular forecasting interface for non-linear/quantile extensions without altering downstream contracts.
2. **How was temporal leakage prevented?**
   All lags, rolling stats, EMAs, and `price_ratio` use per-SKU `groupby("sku").transform(lambda s: s.shift(1)...)`, and train/val/test splits include a 7-day purge so `target_7` windows never cross split boundaries.
3. **Why use a 7-day average demand target?**
   $y_t = \frac{1}{7}\sum_{k=1}^{7} \text{qty}_{t+k}$ smooths daily zero-inflation (`44.29%` zeros) into a stable daily rate (`units/day`) compatible with ROP and RL state inputs.
4. **How was the chronological split constructed?**
   Train `2017-02-02..2018-04-20` (`23,479`), 7-day purge, Val `2018-04-28..2018-06-15` (`2,597`), 7-day purge, Test `2018-06-23..2018-08-17` (`2,968`).
5. **Why are historical `98.45%` accuracy claims not used as the main result?**
   They came from filtering `target_7 > 12` (discarding 91.8% of rows), ungrouped rolling, random `shuffle=True`, and evaluating on `dall` (95% training data).

## Reinforcement Learning (6–11)
6. **Why use Double DQN?**
   Decoupling greedy action selection ($\theta$) from target evaluation ($\theta^-$) prevents Q-value overestimation under steep `-50` stockout penalties.
7. **Why are there 4D and 8D states?**
   4D (`[inventory, forecast, std, sku_norm]`) is the Phase 2 zero-lead-time baseline; 8D adds 3 transit buckets and `lead_time_norm` for delayed-delivery control.
8. **What do the transit buckets represent?**
   Outstanding PO quantities arriving in `1–7`, `8–14`, and `15+` days, normalized by `200`.
9. **Why use 6 discrete actions `{0, 10, 20, 30, 40, 50}`?**
   Preserves the original `InventoryEnv` action space for fair comparison; `ROP_Matched_Action` proves the discrete set itself was not the bottleneck (`-3,379.46` vs. `-3,391.02`).
10. **Why does 8D DDQN have lower fill rate than the 4D LT-trained ablation (`87.22%` vs `95.11%`)?**
    Without pipeline visibility, the 4D ablation over-orders (`1,789.35` holding/mo), keeping shelves nearly full. With pipeline visibility, 8D cuts holding cost by `80%` (`359.23`/mo) and achieves `17.95` turnover, trading `7.88` pp of fill rate.
11. **Why does `ROP_Matched_Action` perform best on total reward/cost?**
    With accurate Phase 1 forecasts and exact `lead_times.csv`, `ROP_Matched_Action` directly computes `IP <= forecast * L + 7 * forecast` without needing 150+ RL episodes across 53 SKUs to learn it from scratch.

## Evaluation & Statistics (12–18)
12. **Why evaluate 53 SKUs?**
    Covers 100% of the Olist category catalog without cherry-picking high-volume items.
13. **Why use 3 random seeds (`101, 202, 303`)?**
    Averages out initial on-hand stock (`randint(15, 60)`) and variable lead-time sampling variance.
14. **Why use SKU-level clustering (`n=53`)?**
    3 seeds on the same SKU share the same historical demand trajectory and are not independent; clustering prevents inflated effective sample size.
15. **Why use both cluster bootstrap and paired permutation tests?**
    Both target the **mean** SKU-level difference, whereas Wilcoxon targets the **pseudomedian/rank-sum** shift (explaining why 8D vs 4D reward has `p_Holm=0.00011` on Wilcoxon vs `p=0.0841` on mean permutation).
16. **What does Holm correction do?**
    Controls family-wise error rate across the 6 comparisons per metric without over-conservative Bonferroni loss.
17. **Difference between unit fill rate and cycle service level?**
    Fill rate is $\sum \text{sales} / \sum D$; cycle service level is the fraction of days with zero unmet demand.
18. **Why report simulation cost units instead of `$`?**
    Reward weights (`1.0 / 0.5 / 50.0`) are uncalibrated simulation parameters, not audited currency values.

## Deployment & Limitations (19–26)
19. **Is the system connected to real suppliers?**
    No—purchase orders are simulated internal SQLite records.
20. **How are POs persisted?**
    In SQLite `purchase_orders` with `order_id`, `expected_delivery_at`, `received_at`, `lead_time_days`, and `status`.
21. **How are duplicate orders prevented?**
    Via unique `idempotency_key` index; identical replays return `idempotent_replay=True`, while mismatched payloads return HTTP `409 Conflict`.
22. **What happens when capacity (`200`) is exceeded?**
    `POST /purchase-orders` rejects `IP + qty > 200` (`409`); receipts that would exceed `200` also raise `409` and roll back atomically without silently discarding stock.
23. **How are deliveries processed?**
    Via `POST /purchase-orders/{id}/receive` or `POST /purchase-orders/process-deliveries` (`as_of_date`), updating `inventory` and `purchase_orders` inside one `BEGIN IMMEDIATE` transaction.
24. **How are zero-day due orders handled before 8D inference?**
    `calculate_transit_buckets` routes `remaining_days <= 0` into `due_for_delivery_qty` (separate from `1–7d`) so due orders are processed before constructing the 8D state.
25. **Why did `test_phase3_leadtime.py` line 175 change in Phase 5?**
    Live `bizchain.db` had `available_capacity == 0` for `beleza_saude`, so Phase 5 capacity clamping returned `0` instead of `dqn_action * 10`.
26. **What is required for real production deployment?**
    ERP/WMS integration, calibrated monetary holding/stockout costs, SKU-level (not category-level) data, and live monitoring.
