"""BizChainConnect FastAPI backend.

Serves the demand forecast and autonomous reorder decisions (Double DQN Reinforcement Learning
by default with Rule-Based Fallback) to the Streamlit dashboard.
"""
from __future__ import annotations

import math
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from sqlalchemy import text

from src import db
from src.inventory_service import (
    build_summary,
    features_from_raw,
    forecast_for_features,
    get_dqn_status,
    latest_feature_rows,
    lead_times,
    prepare_uploaded_frame,
    reorder_decision,
)
from src.purchase_order_service import (
    CapacityExceededError,
    IdempotencyConflictError,
    cancel_purchase_order,
    create_purchase_order,
    get_purchase_order,
    list_purchase_orders,
    process_due_deliveries,
    receive_purchase_order,
)
from src.xgb_forecast import get_model_metadata

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.migrate_purchase_orders_table()
    db.seed_inventory_from_csv()
    yield


app = FastAPI(title="BizChainConnect API", version="1.0.0", lifespan=lifespan)


class Order(BaseModel):
    order_id: str
    date: str
    sku: str
    qty: int
    channel: str = "online"


class PurchaseOrderCreate(BaseModel):
    sku: str
    qty: int
    lead_time_days: int | None = None
    created_at: str | None = None
    idempotency_key: str | None = None
    policy_source: str | None = "MANUAL"
    notes: str | None = None


class PurchaseOrderReceive(BaseModel):
    received_at: str | None = None
    force_early: bool = False


class ProcessDeliveriesRequest(BaseModel):
    as_of_date: str | None = None
    sku: str | None = None


def _summary_rows(policy: str = "DQN", as_of_date: str | None = None) -> list[dict]:
    return build_summary(db.inventory_rows_by_sku(), latest_feature_rows(), policy=policy, as_of_date=as_of_date)


def _forecast_record(sku: str, policy: str = "DQN", as_of_date: str | None = None) -> dict:
    rows = latest_feature_rows()
    match = rows[rows["sku"] == sku]
    if match.empty:
        raise HTTPException(status_code=404, detail="SKU not found")

    forecast = float(forecast_for_features(match)[0])
    inventory = db.inventory_rows_by_sku().get(sku, {"on_hand": 0, "reserved": 0, "snapshot_date": None})
    available = max(0.0, inventory["on_hand"] - inventory["reserved"])
    lead_time = lead_times().get(sku, 7)
    decision = reorder_decision(available, forecast, lead_time, sku=sku, policy=policy, as_of_date=as_of_date)

    return {
        "sku": sku,
        "forecasted_demand": round(forecast, 2),
        "demand_std": decision.get("demand_std"),
        "reorder_point": decision["reorder_point"],
        "lead_time_days": lead_time,
        "on_hand": inventory["on_hand"],
        "reserved": inventory["reserved"],
        "available_inventory": int(available),
        "outstanding_order_qty": decision.get("outstanding_order_qty", 0),
        "in_transit_1_7": decision.get("in_transit_1_7", 0),
        "in_transit_8_14": decision.get("in_transit_8_14", 0),
        "in_transit_15_plus": decision.get("in_transit_15_plus", 0),
        "inventory_position": decision.get("inventory_position", int(available)),
        "available_capacity": decision.get("available_capacity", max(0, 200 - int(available))),
        "suggested_order_qty": decision["suggested_order_qty"],
        "action": decision["action"],
        "stock_status": decision["stock_status"],
        "requested_policy": decision.get("requested_policy", policy),
        "policy": decision.get("policy", policy),
        "decision_source": decision.get("decision_source", decision.get("policy", policy)),
        "model_version": decision.get("model_version"),
        "model_loaded": decision.get("model_loaded", False),
        "fallback_used": decision.get("fallback_used", False),
        "fallback_reason": decision.get("fallback_reason"),
        "dqn_action": decision.get("dqn_action"),
        "q_values": decision.get("q_values"),
        "state_8d": decision.get("state_8d"),
        "recommendation_reason": decision.get("recommendation_reason"),
    }


@app.get("/")
def root():
    return {
        "service": "BizChainConnect API",
        "docs": "/docs",
        "endpoints": [
            "/dashboard/summary",
            "/dashboard/custom_summary",
            "/inventory/{sku}",
            "/forecast/{sku}",
            "/reorder/{sku}",
            "/orders",
        ],
    }


@app.get("/health")
def health():
    dqn = get_dqn_status(state_dim=4)
    dqn_lt = get_dqn_status(state_dim=8)
    xgb_meta = get_model_metadata()
    return {
        "status": "ok" if (dqn["model_loaded"] and dqn_lt["model_loaded"]) else "degraded",
        "ddqn_status": dqn["status"],
        "model_loaded": dqn["model_loaded"],
        "model_version": dqn["model_version"],
        "ddqn_leadtime_status": dqn_lt["status"],
        "leadtime_model_loaded": dqn_lt["model_loaded"],
        "leadtime_model_version": dqn_lt["model_version"],
        "forecast_model_version": xgb_meta.get("model_version"),
        "error": dqn["error"] or dqn_lt["error"],
    }


@app.post("/orders")
def ingest_order(o: Order):
    """Record a sale and decrement the on-hand quantity for that SKU."""
    with db.engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO sales (date, sku, qty, price, promo_flag, channel, order_id) "
                "VALUES (:date, :sku, :qty, 0, 0, :channel, :order_id)"
            ),
            {
                "date": o.date,
                "sku": o.sku,
                "qty": o.qty,
                "channel": o.channel,
                "order_id": o.order_id,
            },
        )
        res = conn.execute(
            text("SELECT on_hand FROM inventory WHERE sku=:sku ORDER BY date DESC LIMIT 1"),
            {"sku": o.sku},
        ).fetchone()
        last_on_hand = res[0] if res else 0
        new_on_hand = max(0, last_on_hand - o.qty)
        conn.execute(
            text(
                "INSERT INTO inventory (date, sku, warehouse, on_hand, reserved) "
                "VALUES (:date, :sku, 'WH1', :on_hand, 0)"
            ),
            {
                "date": datetime.now().strftime("%Y-%m-%d"),
                "sku": o.sku,
                "on_hand": new_on_hand,
            },
        )
    return {"status": "ok", "updated_on_hand": new_on_hand}


@app.get("/dashboard/summary")
def dashboard_summary(
    policy: str = Query("DQN", description="Policy: 'DQN', 'DDQN_LEADTIME', or 'RULE'"),
    as_of_date: str | None = Query(None, description="Simulated reference date (YYYY-MM-DD)"),
):
    """Inventory state and reorder recommendation for every SKU."""
    return _summary_rows(policy=policy, as_of_date=as_of_date)


@app.post("/dashboard/custom_summary")
def dashboard_custom_summary(
    payload: list[dict[str, Any]],
    policy: str = Query("DQN", description="Policy: 'DQN' or 'RULE'")
):
    """Forecast and reorder decisions for an uploaded feature/sales dataset."""
    if not payload:
        raise HTTPException(status_code=400, detail="No rows supplied")

    df = pd.DataFrame(payload)
    df = df.replace({np.nan: None})
    df = prepare_uploaded_frame(df)
    if "sku" not in df.columns or "date" not in df.columns or "qty" not in df.columns:
        raise HTTPException(
            status_code=400,
            detail="Uploaded data must contain 'date', 'sku' and 'qty' columns",
        )

    features = features_from_raw(df)
    inventory = db.inventory_rows_by_sku()
    lead = lead_times()
    forecasts = forecast_for_features(features)

    rows = []
    for (_, row), forecast in zip(features.iterrows(), forecasts):
        sku = row["sku"]
        inv = inventory.get(sku, {"on_hand": 0, "reserved": 0, "snapshot_date": None})
        available = max(0.0, inv["on_hand"] - inv["reserved"])
        lead_time = lead.get(sku, 7)
        decision = reorder_decision(available, float(forecast), lead_time, sku=sku, policy=policy)

        rows.append({
            "sku": sku,
            "available_inventory": int(available),
            "on_hand": int(inv["on_hand"]),
            "reserved": int(inv["reserved"]),
            "forecasted_demand": round(float(forecast), 2),
            "lead_time_days": lead_time,
            "snapshot_date": inv["snapshot_date"],
            **decision,
        })

    return sorted(rows, key=lambda r: r["sku"])


@app.get("/inventory/{sku}")
def inventory(sku: str, policy: str = Query("DQN")):
    """Current warehouse position for one SKU."""
    inv = db.inventory_rows_by_sku().get(sku)
    if inv is None:
        raise HTTPException(status_code=404, detail="SKU not found in inventory")

    available = max(0, inv["on_hand"] - inv["reserved"])
    forecast_row = latest_feature_rows()
    match = forecast_row[forecast_row["sku"] == sku]
    forecast = float(forecast_for_features(match)[0]) if not match.empty else 0.0
    lead_time = lead_times().get(sku, 7)
    decision = reorder_decision(available, forecast, lead_time, sku=sku, policy=policy)

    return {
        "sku": sku,
        "available_inventory": available,
        "on_hand": inv["on_hand"],
        "reserved": inv["reserved"],
        "status": decision["stock_status"],
        "snapshot_date": inv["snapshot_date"],
        "last_updated": inv["snapshot_date"],
        "reorder_point": decision["reorder_point"],
        "forecasted_demand": round(forecast, 2),
        "requested_policy": decision.get("requested_policy", policy),
        "policy": decision.get("policy", policy),
        "decision_source": decision.get("decision_source", decision.get("policy", policy)),
        "model_version": decision.get("model_version"),
        "model_loaded": decision.get("model_loaded", False),
        "fallback_used": decision.get("fallback_used", False),
        "fallback_reason": decision.get("fallback_reason"),
        "dqn_action": decision.get("dqn_action"),
        "suggested_order_qty": decision["suggested_order_qty"],
    }


@app.get("/forecast/{sku}")
def forecast(sku: str, horizon: int = 7, policy: str = Query("DQN"), as_of_date: str | None = Query(None)):
    """Forecasted daily demand and the resulting reorder decision."""
    record = _forecast_record(sku, policy=policy, as_of_date=as_of_date)
    record["horizon"] = horizon
    return record


@app.get("/reorder/{sku}")
def reorder_api(sku: str, policy: str = Query("DQN"), as_of_date: str | None = Query(None)):
    """Reorder recommendation preview for one SKU (zero DB side effects)."""
    record = _forecast_record(sku, policy=policy, as_of_date=as_of_date)
    return {
        "sku": record["sku"],
        "on_hand": record["on_hand"],
        "reserved": record["reserved"],
        "available_inventory": record["available_inventory"],
        "outstanding_order_qty": record["outstanding_order_qty"],
        "in_transit_1_7": record["in_transit_1_7"],
        "in_transit_8_14": record["in_transit_8_14"],
        "in_transit_15_plus": record["in_transit_15_plus"],
        "inventory_position": record["inventory_position"],
        "available_capacity": record["available_capacity"],
        "forecast_next_7_days": record["forecasted_demand"],
        "forecasted_demand": record["forecasted_demand"],
        "demand_std": record["demand_std"],
        "reorder_point": record["reorder_point"],
        "lead_time_days": record["lead_time_days"],
        "suggested_order_quantity": record["suggested_order_qty"],
        "suggested_order_qty": record["suggested_order_qty"],
        "action": record["action"],
        "stock_status": record["stock_status"],
        "policy": record.get("policy", policy),
        "requested_policy": record.get("requested_policy", policy),
        "decision_source": record.get("decision_source", record.get("policy", policy)),
        "model_version": record.get("model_version"),
        "model_loaded": record.get("model_loaded", False),
        "fallback_used": record.get("fallback_used", False),
        "fallback_reason": record.get("fallback_reason"),
        "dqn_action": record.get("dqn_action"),
        "q_values": record.get("q_values"),
        "state_8d": record.get("state_8d"),
        "recommendation_reason": record.get("recommendation_reason"),
        "days_of_supply": math.inf if record["forecasted_demand"] == 0 else round(
            record["available_inventory"] / record["forecasted_demand"], 1
        ),
    }


@app.post("/purchase-orders")
def create_po_endpoint(po: PurchaseOrderCreate):
    """Explicitly create a simulated internal purchase order (supports idempotency_key)."""
    try:
        return create_purchase_order(
            sku=po.sku,
            qty=po.qty,
            lead_time_days=po.lead_time_days,
            created_at=po.created_at,
            idempotency_key=po.idempotency_key,
            policy_source=po.policy_source,
            notes=po.notes,
        )
    except (IdempotencyConflictError, CapacityExceededError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/purchase-orders")
def list_po_endpoint(sku: str | None = Query(None), status: str | None = Query(None)):
    """List purchase orders, optionally filtered by SKU or status."""
    try:
        return list_purchase_orders(sku=sku, status=status)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/purchase-orders/{order_id}")
def get_po_endpoint(order_id: str):
    """Retrieve a single purchase order by its order_id."""
    po = get_purchase_order(order_id)
    if po is None:
        raise HTTPException(status_code=404, detail="Purchase order not found")
    return po


@app.post("/purchase-orders/{order_id}/receive")
def receive_po_endpoint(order_id: str, body: PurchaseOrderReceive | None = None):
    """Receive an outstanding purchase order and atomically increment inventory."""
    req = body or PurchaseOrderReceive()
    try:
        return receive_purchase_order(
            order_id, received_at=req.received_at, force_early=req.force_early
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except CapacityExceededError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/purchase-orders/{order_id}/cancel")
def cancel_po_endpoint(order_id: str):
    """Cancel an outstanding purchase order."""
    try:
        return cancel_purchase_order(order_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/purchase-orders/process-deliveries")
def process_deliveries_endpoint(body: ProcessDeliveriesRequest | None = None):
    """Simulate delivery processing for all POs due on or before as_of_date."""
    req = body or ProcessDeliveriesRequest()
    received = process_due_deliveries(as_of_date=req.as_of_date, sku=req.sku)
    return {"received_count": len(received), "received_orders": received}


@app.get("/dashboard", response_class=HTMLResponse)
def simple_dashboard():
    """Lightweight single-page view of the forecast and reorder endpoints."""
    html = """
    <!doctype html>
    <html>
    <head>
      <meta charset="utf-8"/>
      <title>BizChainConnect — Mini Dashboard</title>
      <style>
        body{font-family: Arial; padding:20px; max-width:900px}
        .card{border:1px solid #ddd;padding:12px;border-radius:8px;margin-bottom:12px}
        .row{display:flex;gap:12px;align-items:center}
      </style>
    </head>
    <body>
      <h2>BizChainConnect — Mini Dashboard</h2>
      <div>
        <label>SKU: <input id="sku" value="SKU_000" /></label>
        <label style="margin-left:12px">Policy:
          <select id="policy">
            <option value="DQN" selected>Double DQN Reinforcement Learning (Option B)</option>
            <option value="RULE">Rule-Based ROP (Option A)</option>
          </select>
        </label>
        <button onclick="load()" style="margin-left:12px">Get Forecast & Reorder</button>
      </div>
      <div id="out" style="margin-top:16px"></div>
      <script>
        async function load(){
          const sku = document.getElementById('sku').value;
          const policy = document.getElementById('policy').value;
          const out = document.getElementById('out');
          out.innerHTML = '<div class="card">Loading...</div>';
          try{
            const f = await fetch(`/forecast/${sku}?horizon=7&policy=${policy}`);
            const fore = await f.json();
            const r = await fetch(`/reorder/${sku}?policy=${policy}`);
            const ro = await r.json();
            out.innerHTML = `
              <div class="card"><strong>Forecast (7 days)</strong><pre>${JSON.stringify(fore,null,2)}</pre></div>
              <div class="card"><strong>Reorder Suggestion (Policy: ${policy})</strong><pre>${JSON.stringify(ro,null,2)}</pre></div>
            `;
          }catch(e){
            out.innerHTML = '<div class="card" style="color:red">Error: '+e.toString()+'</div>';
          }
        }
      </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html)
