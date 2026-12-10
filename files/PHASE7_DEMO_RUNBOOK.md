# Phase 7 Live Demonstration Runbook (Isolated Demo DB)

> **Safety Rule:** Always run the live demo against an isolated temporary SQLite database (`data/demo_bizchain.db` or `tmp_path`)—never overwrite `data/bizchain.db`. All dates are explicitly controlled via `as_of_date`, `created_at`, and `received_at`.

## 1. Create Isolated Demo Database (PowerShell)
```powershell
.\.venv-run\Scripts\python.exe -c "
from pathlib import Path
from sqlalchemy import create_engine, text
from src import db
demo_db = Path('data/demo_bizchain.db')
if demo_db.exists(): demo_db.unlink()
eng = create_engine('sqlite:///' + demo_db.as_posix())
with eng.begin() as c:
    c.execute(text('CREATE TABLE inventory (id INTEGER PRIMARY KEY AUTOINCREMENT, date TEXT, sku TEXT, warehouse TEXT, on_hand INTEGER, reserved INTEGER)'))
    c.execute(text('CREATE TABLE purchase_orders (id INTEGER PRIMARY KEY AUTOINCREMENT, sku TEXT, qty INTEGER, created_at TEXT, status TEXT)'))
    c.execute(text('CREATE TABLE sales (id INTEGER PRIMARY KEY AUTOINCREMENT, date TEXT, sku TEXT, qty INTEGER, price REAL, promo_flag INTEGER, channel TEXT, order_id TEXT)'))
    c.execute(text('INSERT INTO inventory (date, sku, warehouse, on_hand, reserved) VALUES (:d, :s, :w, :o, :r)'), {'d':'2026-01-01','s':'bebes','w':'WH1','o':25,'r':0})
db.migrate_purchase_orders_table(target_engine=eng)
eng.dispose()
print('Demo DB ready:', demo_db)
"
```

## 2. Start Backend & Dashboard
- **Terminal 1 (FastAPI on `:8001` pointing to `demo_bizchain.db`):**
  ```powershell
  .\.venv-run\Scripts\python.exe -c "
  import uvicorn
  from sqlalchemy import create_engine
  from src import db
  db.engine = create_engine('sqlite:///data/demo_bizchain.db')
  uvicorn.run('src.api:app', host='127.0.0.1', port=8001)
  "
  ```
- **Terminal 2 (Streamlit on `:8501`):**
  ```powershell
  .\.venv-run\Scripts\streamlit.exe run src/dashboard.py
  ```

## 3. Live 16-Step Demonstration Sequence (`SKU = bebes`, `LT = 10d`, `on_hand = 25`)
1. **Health Check:** `GET http://127.0.0.1:8001/health` $\to$ `status: "ok"`, `leadtime_model_loaded: true`, `leadtime_model_version: "ddqn_leadtime_v1"`.
2. **Initial Reorder Preview (`2026-01-01`):** `GET /reorder/bebes?policy=DDQN_LEADTIME&as_of_date=2026-01-01` $\to$ `on_hand=25`, `outstanding_order_qty=0`, `suggested_order_qty=10`.
3. **Create Simulated PO (`30` units):**
   ```powershell
   Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8001/purchase-orders" -ContentType "application/json" -Body '{"sku":"bebes","qty":30,"created_at":"2026-01-01","idempotency_key":"conf-demo-1","policy_source":"DDQN_LEADTIME"}'
   ```
   Expected: `status: "in_transit"`, `lead_time_days: 10`, `expected_delivery_at: "2026-01-11"`.
4. **Verify Outstanding PO & 8D State:** `GET /reorder/bebes?policy=DDQN_LEADTIME&as_of_date=2026-01-01` $\to$ `in_transit_8_14=30`, `inventory_position=55`, `state_8d[4]=0.15`.
5. **Advance Simulated Date to `2026-01-11` & Process Due Deliveries:**
   ```powershell
   Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8001/purchase-orders/process-deliveries" -ContentType "application/json" -Body '{"as_of_date":"2026-01-11","sku":"bebes"}'
   ```
   Expected: `received_count: 1`, `new_on_hand: 55`, `status: "received"`.
6. **Post-Receipt Preview:** `GET /reorder/bebes?policy=DDQN_LEADTIME&as_of_date=2026-01-11` $\to$ `on_hand=55`, `outstanding_order_qty=0`, `in_transit_8_14=0`, `suggested_order_qty=0`.
7. **Streamlit Refresh:** Click *Product Predictions* $\to$ select `bebes` $\to$ verify `Simulated Purchase Orders` table shows `received`!
