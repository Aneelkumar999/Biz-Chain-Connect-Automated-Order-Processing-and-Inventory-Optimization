# Phase 5 End-to-End Controlled Demonstration

This demonstration runs against an isolated temporary SQLite database (`demo.db`) so `data/bizchain.db` is never altered.

## Setup
- **SKU:** `bebes` (supplier lead time $L = 10$ days in `data/lead_times.csv`)
- **Starting Inventory:** `on_hand = 25`, `reserved = 0` (`2026-01-01`)
- **Policy:** `DDQN_LEADTIME` (`models/ddqn_leadtime_v1.pt`, 8D state)

## Observed Step-by-Step Sequence

1. **Initial Reorder Preview (No Outstanding POs):**
   - Request: `GET /reorder/bebes?policy=DDQN_LEADTIME&as_of_date=2026-01-01`
   - Observed: `on_hand=25`, `outstanding_order_qty=0`, `inventory_position=25`, `state_8d=[0.125, 0.145954, 0.110304, 0.0, 0.0, 0.0, 0.333333, 0.134615]`, `suggested_order_qty=10`.
2. **Explicit Purchase Order Creation (30 units, 10-day lead time):**
   - Request: `POST /purchase-orders` with `{"sku":"bebes","qty":30,"created_at":"2026-01-01","idempotency_key":"e2e-demo-1","policy_source":"DDQN_LEADTIME"}`
   - Observed: `{"order_id": "PO-0F28AF4ABC", "qty": 30, "lt": 10, "expected": "2026-01-11", "status": "in_transit"}`.
3. **Reorder Preview With Outstanding PO:**
   - Request: `GET /reorder/bebes?policy=DDQN_LEADTIME&as_of_date=2026-01-01`
   - Observed: `on_hand=25`, `in_transit_8_14=30`, `inventory_position=55`, `state_8d[4]=0.15` (`30/200`), `suggested_order_qty=10`.
4. **Receive Purchase Order on Expected Delivery Date (`2026-01-11`):**
   - Request: `POST /purchase-orders/PO-0F28AF4ABC/receive` with `{"received_at":"2026-01-11"}`
   - Observed: `{"order_id": "PO-0F28AF4ABC", "status": "received", "prev_on_hand": 25, "new_on_hand": 55}`.
5. **Reorder Preview After Receipt:**
   - Request: `GET /reorder/bebes?policy=DDQN_LEADTIME&as_of_date=2026-01-11`
   - Observed: `on_hand=55`, `outstanding_order_qty=0`, `in_transit_8_14=0`, `inventory_position=55`, `state_8d=[0.275, 0.145954, 0.110304, 0.0, 0.0, 0.0, 0.333333, 0.134615]`, `suggested_order_qty=0`.
