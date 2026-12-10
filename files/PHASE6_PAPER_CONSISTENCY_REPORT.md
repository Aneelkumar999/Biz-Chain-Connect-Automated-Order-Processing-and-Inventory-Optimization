# Phase 6 Paper Consistency Report

## 1. Manuscript & Title Reconciliation
- **Authoritative Manuscripts Created:** [`paper_conference_v2.tex`](file:///c:/Users/anilk/bizchainconnect/paper_conference_v2.tex) (Springer LNCS `llncs` class) and [`RESEARCH_PAPER_CONFERENCE_V2.md`](file:///c:/Users/anilk/bizchainconnect/RESEARCH_PAPER_CONFERENCE_V2.md). Historical `paper_springer.tex`, `RESEARCH_PAPER_SPRINGER.md`, and `build_*.py` files are preserved untouched.
- **Title:** *"BizChainConnect: A Forecasting-Driven, Lead-Time-Aware Reinforcement Learning Framework for Inventory Optimization"* (removes overstated "Autonomous" claim and reflects simulated PO workflow).

## 2. Forecasting Results Reconciliation (Task 2)
- **Historical Claim (`paper_springer.tex`, `files/show_metrics.py`):** `98.45%` accuracy (`100 - wMAPE`), `R² = 0.9765`/`0.9706`, `MAE = 0.36`, `RMSE = 0.74`, `wMAPE = 1.55%`. Derived from `target_7 > 12` filtering (discarding 91.8% of rows), ungrouped target smoothing, random `shuffle=True` 95/5 split, and in-sample `dall` evaluation.
- **Authoritative Phase 1 Result (`metrics/phase1_forecast_comparison.csv`):** Strict chronological split with 7-day purge across all 53 SKUs (`n = 2,968` test rows, `2018-06-23 .. 2018-08-17`): Ridge (`alpha=0.1`) achieved `MAE=1.2175, RMSE=2.1520, R²=0.9041, wMAPE=25.66%`; XGBoost (`reg:squarederror, log1p`) achieved `MAE=1.3353, RMSE=2.5391, R²=0.8664, wMAPE=28.15%` (`100 - wMAPE = 71.85%` wMAPE-derived proxy).

## 3. RL, Statistical & Cost-Unit Corrections (Tasks 5–8)
- Distinguished `Original DDQN 4D` (`ddqn_baseline_v2.pt`, 0-LT Gaussian), `LT-DDQN 4D Ablation` (`ddqn_4d_leadtime_ablation_v1.pt`, LT-trained without transit buckets), and `Lead-Time DDQN (8D)` (`ddqn_leadtime_v1.pt`).
- Replaced `$` currency labels on uncalibrated reward/cost metrics (`fig4`, `fig5`, and manuscript tables) with **cost units**.
- Reported both deterministic and parametric variable lead-time tables directly from `metrics/phase4_policy_comparison.csv`.
- Reconciled Wilcoxon (`p_Holm = 0.00011`) vs. cluster-bootstrap (`[-124.06, +1259.09]`) and paired permutation (`p = 0.0841`) estimands for 8D vs. Original 4D reward.

## 4. Figure & Compilation Status (Task 11 & Task 13)
- Regenerated [`figures/phase4/`](file:///c:/Users/anilk/bizchainconnect/figures/phase4/) (`fig4` and `fig5` axis labels fixed from `$` to `cost units`; all 12 figures verified against `n=53` SKU clusters).
- **LaTeX Compilation:** `pdflatex` is not installed in this environment; `paper_conference_v2.tex` structure, `\begin`/`\end` environments, and `\cite` keys were validated manually.
