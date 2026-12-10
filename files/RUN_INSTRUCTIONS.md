# How to Run BizChainConnect

The BizChainConnect project consists of two primary services that must be running simultaneously to work correctly: a FastAPI backend and a Streamlit frontend dashboard.

## Prerequisites

Both commands below are run from the project root (`c:\Users\anilk\bizchainconnect`).

> **Note on the environment:** the `venv/` and `.venv/` folders in the repository are
> incomplete — neither contains a `python.exe` launcher, and several installed
> packages (streamlit, torch, scikit-learn, matplotlib) are missing modules. Use
> the `.venv-run` environment described below instead.

### Creating the environment (only needed once)

```powershell
C:\Python313\python -m venv .venv-run
.\.venv-run\Scripts\python.exe -m pip install fastapi "uvicorn[standard]" streamlit xgboost pandas numpy joblib sqlalchemy requests pydantic plotly scikit-learn matplotlib seaborn gymnasium
```

---

## Step 1: Start the API Backend

The backend API handles all the machine learning model inferences and data processing operations.

1. Open a new terminal or PowerShell window.
2. Ensure you are in the project root containing your code.
3. Start the FastAPI server by running the following command:

```bash
# Wait for the server to say "Application startup complete"
.\.venv-run\Scripts\python.exe -m uvicorn src.api:app --port 8001 --reload
```

This will start the API at `http://localhost:8001`. You can view the interactive API documentation and test endpoints at `http://localhost:8001/docs`.

On first start the backend loads the warehouse snapshot from `data/inventory.csv`
into the `inventory` table of `data/bizchain.db` (it is skipped if that table
already holds rows).

---

## Step 2: Start the Streamlit Dashboard

The dashboard provides an interactive user interface to view inventory states, stockouts, and aggregated demand forecasts.

1. Open a **second** (separate) terminal or PowerShell window.
2. Make sure you are also in the project root directory.
3. Start the Streamlit dashboard by running the following command:

```bash
.\.venv-run\Scripts\python.exe -m streamlit run src/dashboard.py
```

This command will automatically open the dashboard in your default web browser, typically located at `http://localhost:8501`.

The dashboard reads from the API at `http://127.0.0.1:8001`, so the backend must
be running first.

---

## API Endpoints

| Method | Path                    | Purpose                                             |
| ------ | ----------------------- | --------------------------------------------------- |
| GET    | `/`                     | Service banner and endpoint index                    |
| GET    | `/health`               | Liveness probe                                       |
| GET    | `/dashboard/summary`    | Inventory state + reorder recommendation per SKU     |
| POST   | `/dashboard/custom_summary` | Forecast + reorder decisions for an uploaded CSV |
| GET    | `/inventory/{sku}`      | Current warehouse position for one SKU               |
| GET    | `/forecast/{sku}`       | Forecasted daily demand and reorder point            |
| GET    | `/reorder/{sku}`        | Reorder recommendation for one SKU                   |
| POST   | `/orders`               | Record a sale and decrement on-hand stock            |
| GET    | `/dashboard`            | Minimal HTML view of forecast and reorder            |

---

## Stopping the Application

To shut down the application, return to each terminal window running the services and press `Ctrl + C` on your keyboard. This will safely stop the server instances.
