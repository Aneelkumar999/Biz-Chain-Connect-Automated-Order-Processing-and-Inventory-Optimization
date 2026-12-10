# Phase 6 Evidence-to-Claim Matrix

| Paper Claim | Source File or Artifact | Relevant Result | Supported? |
|---|---|---|---|
| 53 Olist categories, 597 days (`2017-01-05..2018-08-24`), `44.29%` zeros | `data/features/features_daily_by_sku.csv` | `31,641` rows, `53` SKUs, `44.29%` zeros | **Yes** |
| Supplier lead times `7–19` days (mean `10.19`) | `data/lead_times.csv` | `53` SKUs, `0` nulls, min `7`, max `19` | **Yes** |
| Ridge outperforms XGBoost on Phase 1 chronological holdout (`n=2,968`) | `metrics/phase1_forecast_comparison.csv` | Ridge `RMSE=2.1520, R²=0.9041` vs. XGB `RMSE=2.5391, R²=0.8664` | **Yes** |
| Legacy `98.45%` accuracy / `R²=0.9765` | `paper_springer.tex`, `files/show_metrics.py` | Reproducibility failed on chronological holdout | **Historical Only (Not Supported as Holdout)** |
| 63-day RL holdout (`2018-06-23..2018-08-24`, `159` episodes/policy) | `metrics/phase4_evaluation_config.json`, `phase4_policy_comparison.csv` | `53` SKUs × `3` seeds (`101, 202, 303`) | **Yes** |
| `ROP_Matched_Action` achieves best reward & lowest cost (Det. LT) | `metrics/phase4_policy_comparison.csv` | Reward `-3379.46`, Cost `3620.84` | **Yes** |
| `LT-DDQN 4D Ablation` achieves highest fill rate (`95.11%` Det., `96.06%` Var.) | `metrics/phase4_policy_comparison.csv` | `95.11%` Det. LT, `96.06%` Var. LT | **Yes** |
| `Lead-Time DDQN (8D)` cuts holding cost `80%` vs. 4D ablation (`359.23` vs `1789.35`) | `metrics/phase4_policy_comparison.csv`, `phase4_statistical_analysis.csv` | `17.95` turnover, `p_Holm = 0.00177` (reward), `-7.88%` fill trade-off | **Yes** |
| 8D vs. Original 4D reward difference (`+636.14`) | `phase4_statistical_analysis.csv`, `PHASE4_1_REPORT_CLOSEOUT.md` | Wilcoxon `p_Holm=0.00011`; Boot CI `[-124.06, +1259.09]`, Perm `p=0.0841` | **Yes (Estimand-Qualified)** |
| Persistent SQLite PO lifecycle, idempotency, atomic receipt, 8D live inference | `src/purchase_order_service.py`, `src/api.py`, `tests/test_phase5_purchase_orders.py` | `34 passed` pytest suite + isolated E2E demo | **Yes (Simulated Internal DB)** |
