# BizChainConnect

**Forecasting-Driven, Lead-Time-Aware Reinforcement Learning Framework for Inventory Optimization**

![Python](https://img.shields.io/badge/Python-3.10%2B%20%7C%203.13-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B)
![PyTorch](https://img.shields.io/badge/PyTorch-Double%20DQN-EE4C2C)
![XGBoost](https://img.shields.io/badge/XGBoost-Demand%20Forecasting-189AB4)
![Tests](https://img.shields.io/badge/Pytest-34%20Passed-brightgreen)

BizChainConnect is an end-to-end supply chain decision-support framework that integrates **leak-free daily demand forecasting** (XGBoost and linear/tree baselines) with **lead-time-aware Double Deep Q-Network (DDQN) reinforcement learning**, a **persistent SQLite simulated purchase-order (PO) pipeline**, a **FastAPI** backend, and an interactive **Streamlit** dashboard.

---

## 1. Project Overview

### The Inventory Management Problem
Multi-SKU retail and e-commerce supply chains face two asymmetric operational risks:
- **Stockouts:** Running out of stock causes lost sales and degraded customer service.
- **Overstocking:** Holding excess inventory ties up capital and increases storage overhead.

In real e-commerce transaction data (such as the Brazilian Olist marketplace used in this repository), category-level daily demand is heavily zero-inflated (**44.29% zero-sale days** across 53 categories) while supplier replenishment lead times range from **7 to 19 days** (mean **10.19 days**).

### Why Traditional & Forecasting-Only Methods Fall Short
- **Static heuristics** (fixed Reorder Point or $(s, S)$ rules) rely on stationary demand assumptions and manual parameter tuning.
- **Forecasting-only pipelines** predict future demand but do not account for orders already in transit or multi-period holding vs. stockout trade-offs.
- **Zero-lead-time RL simulators** assume ordered stock arrives instantaneously, ignoring pipeline inventory already on the way.

### How BizChainConnect Addresses These Challenges
BizChainConnect decouples **demand prediction** from **sequential replenishment control** and connects both to a **persistent simulated purchase-order ledger**:
1. A leak-free **27-feature chronological forecasting pipeline** produces daily demand estimates and recent demand volatility.
2. An **8-dimensional Lead-Time-Aware Double DQN** observes on-hand stock, forecasted demand, demand volatility, SKU lead time, and three in-transit order buckets (`1–7`, `8–14`, and `15+` days) to select discrete reorder quantities `{0, 10, 20, 30, 40, 50}`.
3. A **FastAPI + SQLite + Streamlit** application layer manages simulated purchase orders with idempotency keys, capacity enforcement (`200` units/SKU), and atomic delivery receipts.

---

## 2. Key Features

- **Leak-Free Time-Series Feature Engineering (`src/feature_engineering.py`):** Per-SKU `shift(1)` lags, rolling means/stds, EMAs, price/volatility ratios, and cyclical weekday encodings (`dow_sin`, `dow_cos`).
- **Chronological Forecasting & Model Benchmarking (`src/train_xgb.py`):** Strict 7-day purged train/validation/test splits comparing Moving Average, Ridge Regression, Random Forest, and multi-seed XGBoost (`reg:squarederror` and `reg:tweedie`).
- **Canonical 4D & Lead-Time-Aware 8D Double DQN (`src/dqn_agent.py`, `src/rl_leadtime_env.py`):** Smooth L1 loss, Polyak target updates ($\tau = 0.005$), strict checkpoint validation (`strict=True`), and explicit fallback reporting (never silently masking load failures).
- **Persistent Simulated Purchase-Order Lifecycle (`src/purchase_order_service.py`):** Order creation, idempotency conflict detection (`409 Conflict`), cancellation, due-delivery simulation, and atomic `BEGIN IMMEDIATE` inventory receipts.
- **SKU-Clustered Statistical Evaluation (`src/evaluate_policies.py`):** Paired evaluation of 7 continuous and action-matched policies across 53 SKUs × 3 seeds (`159` episodes/policy) with cluster-bootstrap CIs, Wilcoxon signed-rank tests, paired permutation tests, and Holm–Bonferroni correction.
- **FastAPI REST Backend & Streamlit UI (`src/api.py`, `src/dashboard.py`):** Interactive dashboard with live what-if inventory simulation, Q-value inspection, transit-bucket breakdown, and custom CSV upload.

---

## 3. System Architecture

```mermaid
flowchart LR
    A[Olist Daily Per-SKU Data\n53 SKUs x 597 Days] --> B[Feature Engineering\n27 Causal shift-1 Features]
    B --> C[Phase 1 Forecaster\nxgb_model_v2.joblib]
    D[(SQLite DB\ninventory & purchase_orders)] --> E[Transit Buckets\n1-7d, 8-14d, 15+d]
    C --> F[8D Lead-Time State\nInventory + Forecast + Pipeline]
    E --> F
    F --> G[8D Double DQN\nddqn_leadtime_v1.pt]
    G --> H[FastAPI Backend\n:8001]
    H --> I[Streamlit Dashboard\n:8501]
```

<p align="center">
  <img src="figures/phase7/fig_arch_1_overall.png" alt="Overall BizChainConnect Architecture" width="85%"/>
</p>

---

## 4. Technology Stack

| Category | Technologies Used |
|---|---|
| **Language** | Python 3.10+ / 3.13 |
| **Backend API** | FastAPI, Uvicorn, Pydantic |
| **Frontend UI** | Streamlit, Requests |
| **Machine Learning** | XGBoost, scikit-learn (Ridge, Random Forest, StandardScaler), Joblib |
| **Reinforcement Learning** | PyTorch (Double DQN), Gymnasium |
| **Database** | SQLite (`data/bizchain.db`), SQLAlchemy |
| **Data & Statistics** | Pandas, NumPy, SciPy, Statsmodels |
| **Visualization** | Matplotlib, Seaborn, Plotly |
| **Testing & CI/CD** | Pytest, FastAPI `TestClient`, GitHub Actions (`.github/workflows/ci.yml`), Docker / Compose |

---

## 5. Research & Model Methodology

### Demand Forecasting Pipeline (`src/train_xgb.py`)
- **Target:** 7-day future average daily demand within each SKU: $y_t = \frac{1}{7}\sum_{k=1}^{7} \text{qty}_{t+k}$ (`units/day`).
- **27 Canonical Features:** `sku_id`, `lag_{1,7,14,21,28}`, `roll_{3,7,14,28}_mean`, `roll_{3,7,14}_std`, `ema_{7,14,28}`, `revenue_lag_1`, `price_ratio`, `vol_ratio`, `trend_ratio_7_28`, `diff_7_14`, `diff_1`, `dow_sin`, `dow_cos`, `month`, `day`, `weekend`.
- **Chronological Split with 7-Day Purge:**
  - **Train:** `2017-02-02` to `2018-04-20` (`23,479` rows)
  - **Validation:** `2018-04-28` to `2018-06-15` (`2,597` rows)
  - **Holdout Test:** `2018-06-23` to `2018-08-17` (`2,968` rows = `53` SKUs × `56` days)

### Reinforcement Learning & Baseline Policies
- **Original Phase 2 DDQN (`models/ddqn_baseline_v2.pt`):** 4D state `[inventory, forecast, demand_std, sku_norm]`, trained in `InventoryEnv` (0-day lead time, Gaussian demand, 120 episodes).
- **Phase 3 Lead-Time-Aware DDQN (`models/ddqn_leadtime_v1.pt`):** 8D normalized state `[on_hand/200, forecast/50, demand_std/25, in_transit_1_7/200, in_transit_8_14/200, in_transit_15_plus/200, lead_time/30, sku_norm]`, trained in `LeadTimeInventoryEnv` using contiguous historical demand replay (`<= 2018-04-20`) and SKU lead times (`7–19` days) for 150 episodes.
- **Phase 4.1 4D Ablation (`models/ddqn_4d_leadtime_ablation_v1.pt`):** Trained inside `LeadTimeInventoryEnv` (150 episodes) without transit-pipeline features to isolate pipeline visibility effects.
- **Action Space & Reward (`config/rl_config.json`):** Discrete actions `{0, 10, 20, 30, 40, 50}` units capped by `200 - inventory_position`. Reward uses uncalibrated simulation cost units: `r_t = 1.0 * sales - 0.5 * on_hand - 50.0 * unmet_demand`.
- **Classical & Action-Matched Baselines (`src/baseline_policies.py`):** Continuous `Rule-Based ROP`, continuous `(s, S)` (parameterized strictly on `train`), and quantized `ROP_Matched_Action` / `SS_Matched_Action` mapped to `{0, 10, 20, 30, 40, 50}`.

---

## 6. Experimental Results

> **Scientific Transparency Note:** All forecasting metrics below are from the leak-free chronological holdout (`metrics/phase1_forecast_comparison.csv`). Earlier exploratory runs reporting `98.45%` accuracy / `R² = 0.9765` were invalidated by `target_7 > 12` filtering, cross-SKU rolling, and random shuffling. All RL costs are reported in **uncalibrated simulation cost units**, not currency.

### Chronological Forecasting Holdout (`2018-06-23` to `2018-08-17`, $n = 2,968$)

| Model | MAE | RMSE | $R^2$ | wMAPE (%) | $100 - \text{wMAPE}$ Proxy |
|---|---:|---:|---:|---:|---:|
| Moving Average (7d) | 1.3607 | 2.4663 | 0.8740 | 28.68% | 71.32% |
| **Ridge Regression (`alpha=0.1`)** | **1.2175** | **2.1520** | **0.9041** | **25.66%** | **74.34%** |
| Random Forest (200 trees) | 1.3235 | 2.4621 | 0.8744 | 27.90% | 72.10% |
| XGBoost (`reg:squarederror`, `log1p`) | 1.3353 | 2.5391 | 0.8664 | 28.15% | 71.85% |
| XGBoost (`reg:tweedie`, `p=1.2`) | 1.3552 | 2.5751 | 0.8626 | 28.56% | 71.44% |

*Ridge Regression outperformed standalone XGBoost on point-forecasting accuracy; `xgb_model_v2.joblib` (`reg:squarederror, log1p`) is retained as the modular forecasting interface.*

### Inventory Policy Holdout Comparison (`2018-06-23` to `2018-08-24`, `63` days × `53` SKUs × `3` seeds = `159` episodes/policy, clustered to $n = 53$ SKUs)

#### Deterministic Mean Lead Time (`metrics/phase4_policy_comparison.csv`)
| Policy | Unit Fill Rate (%) | Cycle Service Level (%) | Stockouts / mo | Turnover | Monthly Holding (cost units) | Total Cost (cost units) | Total Reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rule-Based ROP (Cont.) | 94.21% | 92.64% | 2.21 | 7.67 | 535.23 | 3,634.36 | -3,391.02 |
| **ROP_Matched_Action** | 94.01% | 92.76% | 2.17 | 9.02 | 482.22 | **3,620.84** | **-3,379.46** |
| (s, S) Policy (Cont.) | 86.65% | 87.33% | 3.80 | 8.85 | 422.53 | 4,699.26 | -4,481.96 |
| SS_Matched_Action | 86.15% | 86.90% | 3.93 | 10.43 | 372.06 | 4,746.42 | -4,532.18 |
| Original DDQN 4D (0-LT) | 86.22% | 87.06% | 3.88 | 8.34 | 863.62 | 5,564.54 | -5,346.01 |
| **LT-DDQN 4D Ablation** | **95.11%** | **93.09%** | **2.07** | 6.80 | 1,789.35 | 6,256.38 | -6,012.81 |
| **Lead-Time DDQN (8D)** | 87.22% | 85.80% | 4.26 | **17.95** | **359.23** | 4,920.10 | -4,709.87 |

- **Trade-Off Summary:** No single policy dominates every objective. `ROP_Matched_Action` achieves the highest total reward and lowest total cost (`p_Holm = 6.8e-6` vs. 8D DDQN). `LT-DDQN 4D Ablation` achieves the highest fill rate (`95.11%`) by over-ordering (`1,789.35` holding/mo), whereas `Lead-Time DDQN (8D)` cuts holding cost by **80%** (`359.23`/mo, `p_Holm = 0.0018` on reward, paired permutation `p = 0.0265`) and achieves the highest turnover (`17.95`) at a `7.88` percentage-point fill-rate trade-off.

---

## 7. Project Directory Structure

```text
bizchainconnect/
├── config/                     # Simulation & reward configuration (rl_config.json)
├── data/                       # Olist raw CSVs, SQLite bizchain.db, lead_times.csv, daily features
├── figures/
│   ├── phase4/                 # 12 statistical & policy comparison charts (fig1..fig12)
│   ├── phase7/                 # 5 architecture & workflow diagrams
│   └── website_photos/         # Captured Streamlit dashboard screenshots
├── files/                      # Phase 4-7 audits, runbooks, Q&A, and presentation scripts
├── metrics/                    # Authoritative CSVs for Phase 1-4.1 benchmarks & stats
├── models/                     # Versioned XGBoost & DDQN checkpoints + JSON metadata
├── src/                        # Core application, ML/RL training, PO service, API & UI
├── tests/                      # Automated pytest suite (34 tests across Phases 1-5.1)
├── backend/                    # Initial scaffolded backend modules
├── frontend/                   # Initial scaffolded frontend modules
├── ml/                         # Initial scaffolded ML modules
├── database/                   # Initial SQL schema
├── datasets/                   # Archived dataset directory
├── deployment/                 # Kubernetes deployment manifests
├── extra_tools_and_reports/    # Historical evaluation & plotting utilities
├── .github/workflows/ci.yml    # GitHub Actions pytest CI workflow
├── conference_slides.pptx      # 12-slide conference presentation deck
├── paper_conference_v2.tex     # Authoritative Springer LNCS LaTeX manuscript
├── RESEARCH_PAPER_CONFERENCE_V2.md  # Markdown mirror of the conference manuscript
└── requirements.txt            # Python dependencies
```

---

## 8. Installation & Setup

1. **Clone the repository (with Git LFS for `models/xgb_model.joblib`):**
   ```bash
   git lfs install
   git clone https://github.com/Aneelkumar999/Biz-Chain-Connect-Automated-Order-Processing-and-Inventory-Optimization.git
   cd Biz-Chain-Connect-Automated-Order-Processing-and-Inventory-Optimization
   ```
2. **Create and activate a Python virtual environment:**
   ```bash
   python -m venv .venv-run
   # Windows PowerShell:
   .\.venv-run\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv-run/bin/activate
   ```
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Configure environment (optional, see `.env.example`):**
   Copy `.env.example` to `.env` if customizing database or host settings. By default, `src/db.py` uses `data/bizchain.db`.
5. **Start the FastAPI backend (Terminal 1):**
   ```bash
   uvicorn src.api:app --host 127.0.0.1 --port 8001 --reload
   ```
   Swagger UI is available at `http://127.0.0.1:8001/docs`.
6. **Start the Streamlit dashboard (Terminal 2):**
   ```bash
   streamlit run src/dashboard.py
   ```
   Access the dashboard at `http://localhost:8501`.

---

## 9. API Documentation (`src/api.py`)

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Reports API status, 4D/8D DDQN load status, and forecast model version |
| `GET` | `/dashboard/summary?policy=DDQN_LEADTIME` | Per-SKU inventory, forecast, and reorder decisions (`DQN`, `DDQN_LEADTIME`, `RULE`) |
| `POST` | `/dashboard/custom_summary` | Forecast and reorder decisions for uploaded CSV rows |
| `GET` | `/inventory/{sku}` | Current warehouse position for one SKU |
| `GET` | `/forecast/{sku}` | Forecasted daily demand and reorder metadata |
| `GET` | `/reorder/{sku}?policy=DDQN_LEADTIME&as_of_date=YYYY-MM-DD` | Read-only reorder preview with 8D state and transit buckets (no DB writes) |
| `POST` | `/orders` | Record a customer sale and decrement `on_hand` inventory |
| `POST` | `/purchase-orders` | Create a simulated internal PO (`idempotency_key` supported; `409` on conflict/capacity) |
| `GET` | `/purchase-orders` | List POs (filterable by `sku` and `status`) |
| `GET` | `/purchase-orders/{order_id}` | Retrieve a single PO by `order_id` |
| `POST` | `/purchase-orders/{order_id}/receive` | Atomically receive an outstanding PO and increment `on_hand` once |
| `POST` | `/purchase-orders/{order_id}/cancel` | Cancel an outstanding PO |
| `POST` | `/purchase-orders/process-deliveries` | Receive all POs due on or before `as_of_date` |

**Example Reorder Preview & PO Creation:**
```bash
curl "http://127.0.0.1:8001/reorder/bebes?policy=DDQN_LEADTIME&as_of_date=2026-01-01"

curl -X POST "http://127.0.0.1:8001/purchase-orders" \
  -H "Content-Type: application/json" \
  -d '{"sku":"bebes","qty":30,"created_at":"2026-01-01","idempotency_key":"demo-1"}'
```

---

## 10. Models & Datasets

- **Datasets (`data/`):** Derived from the Brazilian E-Commerce Public Dataset by Olist, aggregated into 53 product-category SKUs (`data/features/features_daily_by_sku.csv`, `data/lead_times.csv`, `data/product_master.csv`).
- **Active Checkpoints (`models/`):**
  - `models/xgb_model_v2.joblib` + `models/xgb_metadata_v2.json` — Phase 1 leak-free 3-seed XGBoost forecaster.
  - `models/ddqn_baseline_v2.pt` + `models/ddqn_baseline_v2.json` — Phase 2 canonical 4D Double DQN.
  - `models/ddqn_leadtime_v1.pt` + `models/ddqn_leadtime_v1.json` — Phase 3 8D Lead-Time-Aware Double DQN.
  - `models/ddqn_4d_leadtime_ablation_v1.pt` — Phase 4.1 4D lead-time-trained ablation.
  - Historical artifacts (`models/xgb_model.joblib` via Git LFS, `models/dqn_model.pt`, `models/double_dqn_model.pt`) are preserved for reproducibility.

---

## 11. Testing & Validation

Run the full automated test suite across all phases:
```bash
python -m pytest tests/ -v
```
- **Verified Status:** **34 passed, 0 failed** across [`tests/test_phase1_forecasting.py`](tests/test_phase1_forecasting.py), [`tests/test_phase2_ddqn.py`](tests/test_phase2_ddqn.py), [`tests/test_phase3_leadtime.py`](tests/test_phase3_leadtime.py), [`tests/test_phase4_evaluation.py`](tests/test_phase4_evaluation.py), and [`tests/test_phase5_purchase_orders.py`](tests/test_phase5_purchase_orders.py).
- **CI/CD:** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs `python -m pytest -q tests` on pushes and pull requests to `main`.

---

## 12. Visualizations & Screenshots

| Matched-Action vs. Continuous Policies | Cluster-Bootstrap 95% CIs |
|---|---|
| ![Matched Action Comparison](figures/phase4/fig11_matched_action_vs_continuous.png) | ![Cluster Bootstrap CIs](figures/phase4/fig10_statistical_ci.png) |

| Dashboard Actionable Insights | Single Product Deep Dive |
|---|---|
| ![Actionable Insights](figures/website_photos/1_actionable_insights.png) | ![Single Product Deep Dive](figures/website_photos/2_single_product_deepdive.png) |

---

## 13. Research Publication & Conference Materials

- **Conference Manuscript (Springer LNCS LaTeX):** [`paper_conference_v2.tex`](paper_conference_v2.tex) *(Draft; requires local TeX Live / Overleaf compilation with `llncs.cls`)*
- **Markdown Manuscript:** [`RESEARCH_PAPER_CONFERENCE_V2.md`](RESEARCH_PAPER_CONFERENCE_V2.md)
- **Slide Deck (12 Slides):** [`conference_slides.pptx`](conference_slides.pptx)
- **Presentation Script & Q&A:** [`files/PHASE7_PRESENTATION_SCRIPT.md`](files/PHASE7_PRESENTATION_SCRIPT.md), [`files/PHASE7_REVIEWER_QA.md`](files/PHASE7_REVIEWER_QA.md)
- **Live Demo Runbook & Fallback:** [`files/PHASE7_DEMO_RUNBOOK.md`](files/PHASE7_DEMO_RUNBOOK.md), [`files/PHASE7_DEMO_FALLBACK.md`](files/PHASE7_DEMO_FALLBACK.md)

---

## 14. Future Enhancements

- Hybrid Ridge + XGBoost quantile-interval states (`p05..p95`) fed directly into the RL state space.
- Continuous action-space RL (e.g., PPO) to remove discrete 10-unit step constraints.
- Item-level (SKU) modeling with calibrated monetary holding, ordering, and stockout costs.
- External ERP/supplier webhook integration replacing the simulated SQLite purchase-order ledger.

---

## 15. Contributing

1. Fork the repository and create a feature branch from `main`.
2. Add unit/integration tests under `tests/` for any new feature or bug fix.
3. Run `python -m pytest tests/ -v` and ensure all tests pass before opening a pull request.

---

## 16. License & Acknowledgements

- **License:** No explicit `LICENSE` file is currently present in the repository.
- **Dataset Acknowledgement:** Brazilian E-Commerce Public Dataset by Olist.
