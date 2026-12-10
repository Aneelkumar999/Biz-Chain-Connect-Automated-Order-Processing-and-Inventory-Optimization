# Phase 4.1 Report Closeout & Statistical Methodology Notes

## 1. Estimand Reconciliation: Bootstrap CI vs. Wilcoxon Signed-Rank Test
In `metrics/phase4_statistical_analysis.csv` for **Lead-Time DDQN (8D) vs. DDQN Baseline (4D)** on `total_reward` ($n = 53$ SKU clusters):
- **Mean difference:** `+636.14` reward units; **95% cluster-bootstrap CI:** `[-124.06, +1259.09]` (includes `0`).
- **Wilcoxon signed-rank test:** $W = 250.0$, $p_{\text{raw}} = 3.77 \times 10^{-5}$, $p_{\text{Holm}} = 0.00011$.
- **Reason for divergence (different estimands):**
  - The **paired cluster-bootstrap CI** targets the **arithmetic mean** difference ($\mu_\Delta = \mathbb{E}[Y_{\text{8D}} - Y_{\text{4D}}]$), which is heavily influenced by a small number of high-demand categories where 8D experienced large stockout penalties.
  - The **Wilcoxon signed-rank test** targets the **rank-based location shift (pseudomedian)**, where 8D improved reward on the majority of low-to-medium-demand SKUs by cutting holding costs.

## 2. Paired Permutation Test on Mean SKU-Level Differences (Same Estimand as Bootstrap CI)
Two-sided paired sign-flip permutation test (`10,000` permutations, `seed=42`, $n = 53$ SKU-level paired means) on the primary metrics:

| Comparison | Unit Fill Rate ($\Delta$, $p_{\text{perm}}$) | Total Cost ($\Delta$, $p_{\text{perm}}$) | Total Reward ($\Delta$, $p_{\text{perm}}$) |
|---|---:|---:|---:|
| `Lead-Time DDQN (8D) vs DDQN Baseline (4D)` | `+1.01%` ($p = 0.3540$) | `-644.44` ($p = 0.0698$) | `+636.14` ($p = 0.0841$) |
| `Lead-Time DDQN (8D) vs Rule-Based ROP` | `-6.99%` ($p = 0.0001$) | `+1285.74` ($p = 0.0001$) | `-1318.85` ($p = 0.0001$) |
| `Lead-Time DDQN (8D) vs (s, S) Policy` | `+0.58%` ($p = 0.7096$) | `+220.84` ($p = 0.5108$) | `-227.91` ($p = 0.4990$) |
| `DDQN Baseline (4D) vs Rule-Based ROP` | `-7.99%` ($p = 0.0001$) | `+1930.18` ($p = 0.0001$) | `-1954.99` ($p = 0.0001$) |
| `Lead-Time DDQN (8D) vs ROP_Matched_Action` | `-6.78%` ($p = 0.0001$) | `+1299.26` ($p = 0.0001$) | `-1330.41` ($p = 0.0001$) |
| `Lead-Time DDQN (8D) vs DDQN 4D Ablation (LT-Trained)` | `-7.88%` ($p = 0.0001$) | `-1336.28` ($p = 0.0222$) | `+1302.94` ($p = 0.0265$) |

*(Consistent with the cluster-bootstrap 95% CI, the mean-based permutation test for 8D vs. original 4D reward is $p = 0.0841$, whereas 8D vs. 4D LT-Trained Ablation is significant on both mean permutation $p = 0.0265$ and Wilcoxon $p_{\text{Holm}} = 0.0018$.)*

## 3. Model Distinctions & Causal Caveat
- **Original Phase 2 4D (`ddqn_baseline_v2.pt`):** Trained in a 0-day lead-time Gaussian simulator (`InventoryEnv`).
- **Lead-Time-Trained 4D Ablation (`ddqn_4d_leadtime_ablation_v1.pt`):** Trained in `LeadTimeInventoryEnv` (150 episodes, `seed=42`) using only 4D state (`[on_hand_norm, forecast_norm, demand_std_norm, sku_norm]`).
- **Causal Caveat:** These experiments compare fixed trained checkpoints under paired holdout trajectories; they **do not** isolate a pure causal effect of the 8D architecture independent of training convergence, exploration variance, and reward scaling.

## 4. Explicit Service-Level Trade-Off
- In the deterministic lead-time evaluation, `Lead-Time DDQN (8D)` achieved **`87.22%`** unit fill rate vs. **`95.11%`** for `DDQN 4D Ablation (LT-Trained)` — a **7.88–7.89 percentage-point lower fill rate** — in exchange for **80% lower holding cost** (`359.23` vs. `1789.35` cost units/mo) and **2.64× higher turnover** (`17.95` vs. `6.80`).

## 5. Holm–Bonferroni Correction Families
Holm–Bonferroni step-down adjustment was applied **separately per metric** across the family of **6 comparisons**:
1. `Lead-Time DDQN (8D) vs DDQN Baseline (4D)`
2. `Lead-Time DDQN (8D) vs Rule-Based ROP`
3. `Lead-Time DDQN (8D) vs (s, S) Policy`
4. `DDQN Baseline (4D) vs Rule-Based ROP`
5. `Lead-Time DDQN (8D) vs ROP_Matched_Action`
6. `Lead-Time DDQN (8D) vs DDQN 4D Ablation (LT-Trained)`

## 6. Cost Units Clarification
The reward coefficients in `config/rl_config.json` (`unit_sales_reward = 1.0`, `holding_cost_per_unit = 0.5`, `stockout_penalty_per_unit = 50.0`) are **uncalibrated dimensionless simulation cost units** inherited from the original `InventoryEnv`, not calibrated USD/BRL currency amounts.

## 7. Best-Performing Policy per Primary Metric (Deterministic LT)
No single policy dominates all metrics simultaneously:
- **Best Unit Fill Rate (%):** `DDQN 4D Ablation (LT-Trained)` (`95.11%`), followed closely by `Rule-Based ROP` (`94.21%`) and `ROP_Matched_Action` (`94.01%`).
- **Lowest Total Inventory Cost (cost units):** `ROP_Matched_Action` (`3,620.84`), followed by `Rule-Based ROP` (`3,634.36`).
- **Highest Total Reward (cost units):** `ROP_Matched_Action` (`-3,379.46`), followed by `Rule-Based ROP` (`-3,391.02`).
- **Highest Inventory Turnover & Lowest Holding Cost (secondary):** `Lead-Time DDQN (8D)` (`17.95` turnover, `359.23` holding cost units/mo).
