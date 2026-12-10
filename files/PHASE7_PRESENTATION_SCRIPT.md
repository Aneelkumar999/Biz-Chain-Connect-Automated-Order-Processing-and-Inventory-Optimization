# Phase 7 Presentation Script (Planning Assumption: 8–10 Minute Slot)

> **Note:** No conference speaking-slot duration was found in the repository; this script targets an **8–10 minute** presentation, followed by a **4-minute concise version** if the slot is shortened.

---

## Full 8–10 Minute Script

### Slide 1: Title & Research Team (0:30)
- **Main Point:** Introduce BizChainConnect as a forecasting-driven, lead-time-aware RL framework for inventory optimization.
- **Spoken Script:** *"Good morning. Today I present BizChainConnect, a forecasting-driven, lead-time-aware reinforcement learning framework for retail inventory optimization, backed by a persistent simulated purchase-order pipeline."*
- **Transition:** *"Let's start with why traditional inventory rules struggle in real e-commerce settings."*

### Slide 2: Problem Statement & Motivation (0:45)
- **Main Point:** Zero-inflated demand + 7–19 day supplier lead times break static heuristics and zero-lead-time RL.
- **Key Numbers:** `44.29%` zero-sale days; lead times `7–19` days (mean `10.19` days).
- **Spoken Script:** *"In real e-commerce—like the Brazilian Olist marketplace—over 44% of category-days have zero sales, while supplier deliveries take 7 to 19 days. Forecasting alone doesn't tell us how much to order, and an RL agent trained with zero lead time has no awareness of orders already in transit."*
- **Transition:** *"Here is what BizChainConnect contributes to address this gap."*

### Slide 3: Research Objectives & Verified Contributions (0:45)
- **Main Point:** Four concrete engineering and scientific contributions.
- **Spoken Script:** *"First, we build a leak-free, chronologically purged 27-feature forecasting pipeline. Second, we design an 8-dimensional Lead-Time-Aware Double DQN with three transit-pipeline buckets. Third, we run a SKU-clustered paired evaluation across seven policies. And fourth, we integrate the model with a persistent SQLite purchase-order lifecycle."*
- **Transition:** *"Let's look closely at the dataset and how we prevented temporal leakage."*

### Slide 4: Dataset & Leakage-Controlled Forecasting Methodology (0:50)
- **Main Point:** 53 Olist categories, 27 `shift(1)` features, 7-day target, 7-day purged chronological split.
- **Key Numbers:** `53` SKUs, `31,641` daily rows, `23,479` train / `2,597` val / `2,968` test (`56` days: `2018-06-23..2018-08-17`).
- **Spoken Script:** *"We aggregate Olist orders into 53 product categories over 597 days. All 27 lag, rolling, EMA, and price-ratio features use strict per-SKU `shift(1)` so zero future information leaks. We also enforce a 7-day purge between train, validation, and the 56-day holdout test."*
- **Transition:** *"Let's examine the honest forecasting benchmark results."*

### Slide 5: Forecasting Results — Ridge vs. XGBoost (0:50)
- **Main Point:** Ridge outperformed XGBoost on the leak-free chronological holdout; legacy `98.45%` was leaky/filtered.
- **Key Numbers:** Ridge `RMSE=2.1520, R²=0.9041`; XGBoost `RMSE=2.5391, R²=0.8664, wMAPE=28.15%`.
- **Spoken Script:** *"Earlier exploratory runs reported 98.45% accuracy by filtering out 92% of low-volume rows and shuffling time-series splits. Once we removed leakage and evaluated all 53 categories chronologically, Ridge regression achieved the best R² of 0.9041, outperforming XGBoost at 0.8664. We report this honestly and retain XGBoost as a modular downstream forecaster."*
- **Transition:** *"Now let's see how forecasts feed into our inventory optimization layer."*

### Slide 6: Inventory Optimization Architecture (0:45)
- **Main Point:** Discrete `{0..50}` actions, `IP = OnHand + Outstanding - Reserved`, capacity `200`, uncalibrated cost units.
- **Key Numbers:** Actions `{0,10,20,30,40,50}`; reward weights `1.0` sales, `0.5` holding, `50.0` stockout.
- **Spoken Script:** *"Our RL environment enforces a 200-unit capacity via inventory position. Note that our reward weights—1.0 per sale, 0.5 per held unit, and 50.0 per unmet unit—are uncalibrated simulation cost units, not monetary currency."*
- **Transition:** *"Next, let's compare our 4D and 8D Double DQN models."*

### Slide 7: Original 4D DDQN vs. Lead-Time-Aware 8D DDQN (0:50)
- **Main Point:** Distinguish Phase 2 0-LT 4D, Phase 4.1 LT-trained 4D ablation, and Phase 3 8D DDQN.
- **Key Numbers:** 8D cuts holding cost `80%` vs. 4D ablation (`359.23` vs. `1,789.35` cost units/mo) with a `7.88` pp fill-rate trade-off.
- **Spoken Script:** *"Our Phase 2 4D model was trained with zero lead time. To isolate the effect of pipeline visibility, we trained a 4D ablation inside the same lead-time simulator. Without seeing in-transit stock, the 4D ablation over-orders, incurring 1,789 cost units per month in holding. Adding the three transit buckets in our 8D model cuts holding cost by 80% to 359 units."*
- **Transition:** *"Let's look at the full 7-policy evaluation protocol."*

### Slide 8: Experimental Setup & 7 Baseline Policies (0:45)
- **Main Point:** 63-day causal holdout (`2018-06-23..2018-08-24`), 159 episodes/policy, `n=53` SKU clusters, Holm correction.
- **Spoken Script:** *"Because daily simulation does not need a 7-day future label, we evaluate all 53 SKUs over the full 63-day untouched holdout across 3 seeds—159 paired episodes per policy—clustered to 53 SKU-level means with 10,000-replicate bootstrap CIs and Holm–Bonferroni correction."*
- **Transition:** *"Here are the comparative results."*

### Slide 9: Comparative Results & Statistical Findings (1:00)
- **Main Point:** No single policy wins every metric; clear trade-offs emerge.
- **Key Numbers:** `ROP_Matched_Action` reward `-3,379.46`, cost `3,620.84`; `4D Ablation` fill `95.11%`; `8D DDQN` turnover `17.95`, holding `359.23`.
- **Spoken Script:** *"No single policy dominates every objective. Quantized ROP_Matched_Action achieves the best total reward and lowest total cost. The 4D ablation achieves the highest fill rate at 95.11%. And our 8D Lead-Time DDQN achieves the highest turnover at 17.95 and lowest holding cost at 359.23, though at a 7.88 percentage-point fill-rate trade-off."*
- **Transition:** *"Let's see how this runs end-to-end in our live simulated PO pipeline."*

### Slide 10: Simulated Purchase-Order Workflow & Live Demo (0:50)
- **Main Point:** Atomic SQLite POs, idempotency (`409`), 0-day `due_for_delivery_qty`, `bebes` walkthrough.
- **Spoken Script:** *"In production, simulated purchase orders persist in SQLite with idempotency keys and atomic receipt transactions. On category `bebes` with a 10-day lead time, creating a 30-unit PO populates the 8–14 day bucket (`0.15` normalized), and receiving it increments stock from 25 to 55 once, dropping the next recommendation to zero."*
- **Transition:** *"Finally, let's review our limitations and conclusions."*

### Slide 11: Limitations & Discussion (0:40)
- **Main Point:** Category aggregation, Ridge > XGBoost, parametric Normal lead times, uncalibrated costs, simulated POs.
- **Spoken Script:** *"We acknowledge five key limitations: 53 category aggregates rather than item-level SKUs, Ridge beating XGBoost on point accuracy, parametric Normal lead-time noise, uncalibrated cost units, and internal simulated POs without external ERP integration."*
- **Transition:** *"To wrap up..."*

### Slide 12: Conclusion & Future Work (0:40)
- **Main Point:** 34/34 passing tests, reproducible benchmark, future work in quantile-informed continuous RL.
- **Spoken Script:** *"BizChainConnect delivers a fully reproducible, 34-test-verified pipeline linking forecasting, lead-time-aware RL, and PO tracking. Future work will feed quantile uncertainty intervals into continuous PPO policies and calibrate real monetary costs. Thank you."*

---

## Concise 4-Minute Version (If Slot Is Shortened)
- **Slides 1–3 (0:45):** Introduce BizChainConnect, 44.29% zero-sale demand, 7–19 day lead times, and the 4 contributions.
- **Slides 4–5 (0:55):** 53 SKUs, 27 `shift(1)` features, 7-day purged chronological split; Ridge (`R²=0.9041`) beats XGBoost (`R²=0.8664`), replacing legacy leaky `98.45%` claims.
- **Slides 6–9 (1:30):** 8D state with 3 transit buckets vs. 4D ablation; 63-day holdout (`n=53` SKU clusters). `ROP_Matched_Action` wins total reward (`-3,379.46`), `4D Ablation` wins fill rate (`95.11%`), `8D DDQN` wins turnover (`17.95`) and lowest holding (`359.23`, 80% lower than 4D ablation).
- **Slides 10–12 (0:50):** Persistent SQLite PO lifecycle (`bebes` 25 -> +30 -> 55), key limitations, and 34/34 passing tests.
