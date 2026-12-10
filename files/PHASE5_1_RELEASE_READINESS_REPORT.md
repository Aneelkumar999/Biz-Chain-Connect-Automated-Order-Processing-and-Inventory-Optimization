# Phase 5.1 Release-Readiness & Regression Audit Report

## 1. Phase 3 Test Modification Audit (`tests/test_phase3_leadtime.py`)
- **Changed Line (175):** `assert r_lt["suggested_order_qty"] == r_lt["dqn_action"] * 10` $\to$ `assert r_lt["suggested_order_qty"] == min(r_lt["dqn_action"] * 10, r_lt["available_capacity"])`.
- **Root Cause:** In the live `data/bizchain.db` snapshot, `beleza_saude` has `available_inventory >= 200` (`available_capacity == 0`). When Phase 5 added capacity clamping (`min(action * 10, available_capacity)`), `dqn_action = 2` (`20` units) was legitimately clamped to `0` (`AssertionError: 0 == 2 * 10`).
- **Assessment:** Corrected an obsolete pre-capacity-clamping test assumption; Phase 3 invariants remain intact, and `test_phase5_1_api_409_conflict_and_unclamped_ddqn_action` explicitly verifies `suggested_order_qty == dqn_action * 10` when `available_capacity >= 50`.

## 2. Capacity & Inventory-Position Verification (`MAX_INVENTORY = 200`)
- **Verified & Fixed Defects:**
  - Removed silent `min(MAX_INVENTORY, prev_on_hand + qty)` stock truncation at receipt; `receive_purchase_order` now raises `CapacityExceededError` (HTTP `409 Conflict`) and rolls back the transaction if `prev_on_hand + qty > 200`.
  - Wrapped `create_purchase_order`, `receive_purchase_order`, and `cancel_purchase_order` in serialized SQLite `BEGIN IMMEDIATE` transactions (`_immediate_tx`), preventing concurrent threads from breaching `inventory_position <= 200`.
- **Verified Cases (in `tests/test_phase5_purchase_orders.py`):** `150 + 30` OK; `150 + 60` rejected (`409`); `150 + 30 + 30` rejected (`409`); `on_hand` rising to `180` before `30u` delivery rolls back cleanly; independent SKU capacities; 2-thread concurrent capacity race (`1` succeeds, `1` rejected).
- **Reservations:** `inventory.reserved` is subtracted from `on_hand` (`avail = max(0, on_hand - reserved)`) consistently across `calculate_inventory_position`, `create_purchase_order`, and `api.py`.

## 3. Idempotency & Transaction-Safety Results
- **Fixed Defect:** Reusing an `idempotency_key` with a different `(sku, qty, lead_time_days)` now raises `IdempotencyConflictError` (HTTP `409 Conflict`) instead of silently replaying the old PO.
- **Verified:** Identical key + payload returns `idempotent_replay=True` with no duplicate row; repeated receipt raises `ValueError` (`400`); cancelled POs are excluded from `outstanding_order_qty`; failed receipts roll back both `inventory` and `purchase_orders`.

## 4. Date & Time Handling Results
- **Fixed Defect:** `calculate_transit_buckets` previously clamped `rem = max(1, ...)`, placing 0-day due orders into `in_transit_1_7`. Now `rem = int((exp_dt - ref_dt).days)` routes `rem <= 0` into `due_for_delivery_qty`, `1..7` into `in_transit_1_7`, `8..14` into `in_transit_8_14`, and `15+` into `in_transit_15_plus`.
- **Reproducibility:** All date-dependent functions accept explicit `created_at` / `received_at` / `as_of_date` (`YYYY-MM-DD`, UTC fallback when omitted). The `2026-01-01 .. 2026-01-11` demo ran on an isolated temporary SQLite DB (`demo.db`); `data/bizchain.db` still has `0` rows in `purchase_orders`.

## 5. 8D State-Contract Verification
Verified exact feature order and Phase 3 normalization (`config/rl_config.json`):
`[on_hand/200, forecast/50, std/25, in_transit_1_7/200, in_transit_8_14/200, in_transit_15_plus/200, lead_time/30, sku_id/52]` (`float32`, shape `(8,)`, finite values, `strict=True` loading of `models/ddqn_leadtime_v1.pt`, no silent 4D fallback).

## 6. Migration Compatibility Results
- Verified `db.migrate_purchase_orders_table()` is idempotent (safe on repeated runs), preserves pre-existing legacy `purchase_orders` rows, and leaves `data/bizchain.db` untouched (`purchase_orders` count = `0`, `inventory` count = `31,641`).

## 7. API & Frontend Smoke-Test Results
- Verified `POST /purchase-orders` (`200`, `400`, `409`), `GET /purchase-orders`, `GET /purchase-orders/{id}`, `POST /purchase-orders/{id}/receive` (`200`, `400`, `404`, `409`), `POST /purchase-orders/{id}/cancel`, `POST /purchase-orders/process-deliveries`, `GET /reorder/{sku}` (zero DB side effects), and `src/dashboard.py` syntax compilation (`py_compile`).

## 8. Initial Phase 5 Failure History
1. **SQLite schema inspection:** `sqlite_master` query failed with `SyntaxError` due to PowerShell quote escaping inside `-c "..."`; fixed using parameterized `?` query.
2. **First E2E demo:** SQLAlchemy `text()` raised `ArgumentError` on positional `?` tuple params and Windows `TemporaryDirectory` cleanup hit `PermissionError` on open SQLite handle; fixed with named `:param` binds and `eng.dispose()`.
3. **First full pytest run:** `test_16` failed (`assert 0 == 2 * 10`) due to `beleza_saude` having `0` remaining capacity in `bizchain.db`; updated `test_16` assertion and added unclamped `bebes` test.

## 9. Test Coverage Matrix (`tests/test_phase5_purchase_orders.py`)

| Requirement | Test Function | Scenario | Result |
|---|---|---|---|
| Non-destructive migration & idempotency | `test_1_...`, `test_phase5_1_zero_day_...` | Legacy table + double migration | PASSED |
| PO validation & idempotent replay/conflict | `test_2_3_4_18_...`, `test_phase5_1_api_409_...` | Invalid SKU/qty, replay, `409` conflict | PASSED |
| Transit buckets (`0,1,7,8,14,15d`) & isolation | `test_6_7_8_9_21_...`, `test_phase5_1_zero_day_...` | Multi-SKU, cancel, receipt, 0d due | PASSED |
| Capacity (`200`), concurrency & atomic receipt | `test_5_12_13_14_15_...`, `test_phase5_1_capacity_...` | `150+30`, `150+60`, race, rollback | PASSED |
| Live 8D API, preview no-op, delivery sim | `test_10_11_16_17_19_20_22_...` | E2E `bebes` flow + strict fallback | PASSED |

## 10. Full Regression Suite Results
`.\.venv-run\Scripts\python.exe -m pytest tests/ -v`:
- **34 passed, 0 failed, 0 skipped, 0 errored** in `65.69s` (`8` Phase 1 + `6` Phase 2 + `7` Phase 3 + `5` Phase 4/4.1 + `8` Phase 5/5.1).

## 11 & 12. Git Status & Remaining Limitations
- Branch: `conference-fixes-dec-2026`. No commits or pushes performed.
- **Limitation:** Live Streamlit UI rendering was verified via `py_compile` and API endpoint tests rather than a headless browser session.
