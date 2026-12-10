# src/reorder.py  -- reorder recommendation for a single SKU
from src.db import inventory_rows_by_sku
from src.inventory_service import (
    forecast_for_features,
    latest_feature_rows,
    lead_times,
    reorder_decision,
)


def compute_reorder(sku: str, policy: str = "DQN"):
    """Return the reorder recommendation for ``sku`` using DQN (Option B) or RULE (Option A)."""
    rows = latest_feature_rows()
    match = rows[rows["sku"] == sku]
    if match.empty:
        return {"error": "SKU not found", "sku": sku}

    inv = inventory_rows_by_sku().get(sku)
    if inv is None:
        return {"error": "SKU not found in inventory", "sku": sku}

    forecast = float(forecast_for_features(match)[0])
    lead_time = lead_times().get(sku, 7)
    on_hand = int(inv["on_hand"])
    reserved = int(inv["reserved"])
    available = max(0, on_hand - reserved)

    decision = reorder_decision(available, forecast, lead_time, sku=sku, policy=policy)

    return {
        "sku": sku,
        "on_hand": on_hand,
        "reserved": reserved,
        "available_inventory": available,
        "forecast_next_7_days": round(forecast, 2),
        "forecasted_demand": round(forecast, 2),
        "avg_daily_sales": round(forecast, 2),
        "lead_time_days": lead_time,
        "reorder_point": decision["reorder_point"],
        "suggested_order_quantity": decision["suggested_order_qty"],
        "suggested_order_qty": decision["suggested_order_qty"],
        "action": decision["action"],
        "stock_status": decision["stock_status"],
        "days_of_supply": decision["days_of_supply"],
        "policy": decision.get("policy", policy),
        "dqn_action": decision.get("dqn_action"),
        "q_values": decision.get("q_values"),
        "recommendation_reason": decision.get("recommendation_reason"),
    }


if __name__ == "__main__":
    print("Testing with Option B (DQN):")
    for sku in sorted(latest_feature_rows()["sku"].unique())[:3]:
        print(compute_reorder(sku, policy="DQN"))
