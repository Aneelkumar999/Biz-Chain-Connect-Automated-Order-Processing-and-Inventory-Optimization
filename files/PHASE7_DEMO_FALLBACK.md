# Phase 7 Offline Fallback Demonstration Package

Use this fallback package if conference Wi-Fi or local services are unavailable. All outputs below are genuine captured artifacts from controlled Phase 5/5.1 execution.

## 1. Captured Dashboard Screenshots
- `figures/website_photos/1_actionable_insights.png` — Actionable Insights priority reorder table.
- `figures/website_photos/2_single_product_deepdive.png` — Single SKU deep dive & Q-value breakdown.
- `figures/website_photos/3_global_overview.jpg` — Global inventory vs. reorder point overview.

## 2. Genuine Observed API & 8D State Sequence (`SKU = bebes`, `LT = 10d`)

1. **Before PO (`2026-01-01`, `on_hand = 25`):**
   ```json
   {"on_hand": 25, "outstanding": 0, "inv_pos": 25, "state_8d": [0.125, 0.145954, 0.110304, 0.0, 0.0, 0.0, 0.333333, 0.134615], "suggested": 10}
   ```
2. **PO Created (`POST /purchase-orders`):**
   ```json
   {"order_id": "PO-0F28AF4ABC", "qty": 30, "lt": 10, "expected": "2026-01-11", "status": "in_transit"}
   ```
3. **With Outstanding PO (`2026-01-01`):**
   ```json
   {"on_hand": 25, "in_transit_8_14": 30, "inv_pos": 55, "state_8d": [0.125, 0.145954, 0.110304, 0.0, 0.15, 0.0, 0.333333, 0.134615], "suggested": 10}
   ```
   *(Notice `state_8d[4] = 30 / 200 = 0.15` accurately reflects the order arriving in 10 days.)*
4. **Due Delivery Received (`2026-01-11`):**
   ```json
   {"order_id": "PO-0F28AF4ABC", "status": "received", "prev_on_hand": 25, "new_on_hand": 55}
   ```
5. **After Receipt (`2026-01-11`):**
   ```json
   {"on_hand": 55, "outstanding": 0, "in_transit_8_14": 0, "inv_pos": 55, "state_8d": [0.275, 0.145954, 0.110304, 0.0, 0.0, 0.0, 0.333333, 0.134615], "suggested": 0}
   ```
   *(Stock increases once from 25 to 55, `in_transit_8_14` resets to 0, and `suggested` drops to `0`.)*
