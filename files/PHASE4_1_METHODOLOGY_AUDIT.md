# Phase 4.1 Methodology & Statistical Integrity Audit

## 1. Holdout Evaluation Horizon Audit (56-Day vs. 63-Day Resolution)
- **Source File:** `data/features/features_daily_by_sku.csv` (`31,641` rows = `53` SKUs × `597` continuous days from `2017-01-05` to `2018-08-24`). Zero duplicate `(sku, date)` pairs, zero missing dates, zero missing `qty` values.
- **Why Phase 1 had 56 days (`2018-06-23 .. 2018-08-17`, `2,968` rows):** Phase 1 supervised forecasting requires the 7-day-ahead label `target_7(t) = (1/7) * sum_{k=1..7} qty(t+k)`, which is undefined (`NaN`) for the final 7 days (`2018-08-18 .. 2018-08-24`).
- **Why Phase 4 has 63 days (`2018-06-23 .. 2018-08-24`, `3,339` rows):** Inventory simulation requires only causal features `X_t` (using `<= t-1` data) and actual daily demand `qty[t]`—it does not require `target_7(t)`. All 63 days per SKU (`2018-06-23 .. 2018-08-24`) are genuine, untouched historical holdout observations; neither `2018-06-23..2018-08-17` nor `2018-08-18..2018-08-24` was ever used for training (`<= 2018-04-20`), validation (`2018-04-28..2018-06-15`), tuning, or model selection.
- **Decision:** Retain the 63-day (`2018-06-23 .. 2018-08-24`) holdout for both deterministic and parametric variable lead-time evaluations, explicitly distinguished from the 56-day (`2018-06-23 .. 2018-08-17`) Phase 1 forecast-origin test.

## 2. SKU-Clustered Statistical Inference
- Each policy is evaluated over `53` SKUs × `3` seeds (`[101, 202, 303]`) = `159` episodes. Because 3 seeds of the same SKU share the same historical demand trajectory, they are **not** independent observations.
- **Corrected Protocol:**
  1. Average the 3 seed outcomes per `(sku, policy)` to obtain **53 SKU-level paired means** ($n = 53$).
  2. Compute **95% Paired Cluster Bootstrap Confidence Intervals** (`10,000` replicates, `STAT_SEED = 42`) by resampling the 53 SKUs with replacement (retaining all 3 seeds per sampled SKU).
  3. Run the non-parametric **Wilcoxon signed-rank test** on the 53 SKU-level paired differences.
  4. Apply **Holm–Bonferroni step-down correction** across the 6 predefined policy comparisons per metric, reporting both raw and Holm-adjusted $p$-values.
- **Metric Definitions:**
  - **Unit Fill Rate (%):** $\frac{\sum \text{sales}_t}{\sum D_t} \times 100$ (fraction of total demanded units fulfilled).
  - **Cycle Service Level (%):** $\frac{\sum \mathbb{I}(\text{unmet\_demand}_t = 0)}{T} \times 100$ (fraction of days with zero stockout).

## 3. Baseline Parameter Verification (Zero Test-Data Leakage)
- **Rule-Based ROP (`RuleROPPolicy`):** Uses Phase 1 XGBoost forecast $\hat{y}_t$ (from `<= t-1` features), SKU mean lead time $L$ from `data/lead_times.csv`, `safety_stock = max(5.0, 7 * forecast)`, `ROP = min(200, forecast * L + safety_stock)`, `target_S = min(200, ROP + 14 * forecast)`. Orders `ceil(target_S - IP)` when `IP <= ROP` (where `IP = on_hand + in_transit - reserved`).
- **`(s, S)` Policy (`SSPolicy`):** Parameters $(s_{\text{sku}}, S_{\text{sku}})$ computed **strictly from `train` (`<= 2018-04-20`)**: $s = \min(190, \mu_{\text{train}} L + 1.65 \sigma_{\text{train}} \sqrt{L})$, $S = \min(200, s + \max(10, 14 \mu_{\text{train}}))$.
- **Matched-Action Variants (`ROP_Matched_Action`, `SS_Matched_Action`):** Compute the exact same continuous recommendation, then quantize to the nearest feasible action in `{0, 10, 20, 30, 40, 50}` respecting `headroom = max(0, 200 - IP)`.
- **Identical Accounting:** All 7 policies share `step_with_order_qty` and `config/rl_config.json` (`1.0 * sales - 0.5 * on_hand - 50.0 * unmet_demand`).

## 4. Model-Training Environment Distinction & 4D Ablation
- The Phase 2 4D DDQN (`ddqn_baseline_v2.pt`) was trained in a **0-day lead-time** Gaussian simulator (`InventoryEnv`), whereas Phase 3 8D DDQN (`ddqn_leadtime_v1.pt`) was trained in `LeadTimeInventoryEnv` with historical replay and supplier lead times.
- Therefore, differences between `Lead-Time DDQN (8D)` and `DDQN Baseline (4D)` reflect **both** the training environment and the 8D pipeline state. To isolate the 8D pipeline state effect, Phase 4.1 adds `DDQN 4D Ablation (LT-Trained)` (`models/ddqn_4d_leadtime_ablation_v1.pt`), trained in `LeadTimeInventoryEnv` with the same 150-episode budget and `seed=42` using only `[on_hand_norm, forecast_norm, demand_std_norm, sku_norm]`.
