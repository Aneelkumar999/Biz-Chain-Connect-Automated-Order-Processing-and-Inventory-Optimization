"""Inventory and demand services backing the FastAPI layer."""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.dqn_agent import load_ddqn_checkpoint
from src.feature_engineering import (
    MODEL_FEATURES,
    add_sku_encoding,
    build_sku_mapping,
    engineer_features,
    model_matrix,
)
from src.sku_encoder import load_sku_map
from src.xgb_forecast import cached_predict_demand, get_model_metadata, load_models

BASE_DIR = Path(__file__).resolve().parent.parent
DAILY_FEATURE_FILE = BASE_DIR / "data" / "features" / "features_daily_by_sku.csv"
PRODUCT_FILE = BASE_DIR / "data" / "product_master.csv"
DDQN_MODEL_FILE = BASE_DIR / "models" / "ddqn_baseline_v2.pt"
DDQN_META_FILE = BASE_DIR / "models" / "ddqn_baseline_v2.json"

SAFETY_DAYS = 7
MIN_SAFETY_STOCK = 50
TARGET_COVER_DAYS = 30
LOW_STOCK_THRESHOLD = 20


@lru_cache(maxsize=1)
def training_sku_ids() -> dict[str, int]:
    """Return the canonical 53-SKU mapping from Phase 1 model metadata."""
    meta = get_model_metadata()
    sku_ids = meta.get("sku_ids") or {}
    if sku_ids:
        return dict(sku_ids)
    df = pd.read_csv(DAILY_FEATURE_FILE, usecols=["sku"])
    return build_sku_mapping(df["sku"])


@lru_cache(maxsize=1)
def latest_feature_rows() -> pd.DataFrame:
    """Most recent engineered feature row per SKU using the canonical Phase 1 recipe."""
    raw = pd.read_csv(DAILY_FEATURE_FILE)
    engineered = engineer_features(raw)
    engineered = engineered.dropna(subset=[c for c in MODEL_FEATURES if c != "sku_id"])
    engineered = engineered.sort_values(["sku", "date"])
    latest = engineered.groupby("sku", as_index=False).tail(1).reset_index(drop=True)
    return add_sku_encoding(latest, training_sku_ids())


@lru_cache(maxsize=1)
def recent_demand_std() -> dict[str, float]:
    """Standard deviation of the last 14 days of demand, per SKU."""
    df = pd.read_csv(DAILY_FEATURE_FILE, usecols=["sku", "date", "qty"])
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["sku", "date"])
    recent = df.groupby("sku").tail(14)
    return {sku: float(g["qty"].std() or 0.0) for sku, g in recent.groupby("sku")}


def predict_demand(feature_df: pd.DataFrame) -> np.ndarray:
    """Predict daily average demand (units/day) via the shared Phase 1 interface."""
    load_models()
    matrix = model_matrix(feature_df)
    return np.array(
        [cached_predict_demand(tuple(float(v) for v in row)) for row in matrix],
        dtype=np.float32,
    )


@lru_cache(maxsize=1)
def lead_times() -> dict[str, int]:
    """Supplier lead time per SKU, in days."""
    df = pd.read_csv(PRODUCT_FILE, usecols=["sku", "lead_time_days"])
    return {row.sku: int(row.lead_time_days) for row in df.itertuples()}


def get_ddqn_metadata() -> dict:
    """Load metadata for the canonical 4D Double DQN checkpoint if present."""
    if DDQN_META_FILE.exists():
        with open(DDQN_META_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@lru_cache(maxsize=4)
def get_dqn_status(checkpoint_path: str | None = None) -> dict:
    """Load the canonical 4D DDQN model strictly and report explicit status."""
    target = Path(checkpoint_path) if checkpoint_path else DDQN_MODEL_FILE
    meta = get_ddqn_metadata()
    version = meta.get("model_version", "ddqn_baseline_v2") if target == DDQN_MODEL_FILE else target.stem

    if not target.exists():
        return {
            "status": "unavailable",
            "model_loaded": False,
            "model_version": None,
            "checkpoint": str(target),
            "error": f"DDQN checkpoint not found: {target}",
            "model": None,
        }

    try:
        model = load_ddqn_checkpoint(target, state_dim=4, action_dim=6, device="cpu")
        return {
            "status": "loaded",
            "model_loaded": True,
            "model_version": version,
            "checkpoint": str(target),
            "error": None,
            "model": model,
        }
    except Exception as exc:
        return {
            "status": "invalid_checkpoint",
            "model_loaded": False,
            "model_version": None,
            "checkpoint": str(target),
            "error": str(exc),
            "model": None,
        }


def load_dqn_model(checkpoint_path: str | None = None):
    """Return the strictly loaded DDQN PyTorch module, or None if unavailable/invalid."""
    return get_dqn_status(checkpoint_path)["model"]


@lru_cache(maxsize=1)
def get_sku_map_info():
    """Mapping of SKU name to integer code and maximum code for normalization."""
    sku_to_id, _, max_sku_id = load_sku_map()
    return sku_to_id, max(1, max_sku_id)


def stock_status(available: float) -> str:
    """Absolute stock level of a SKU, independent of the reorder decision."""
    if available <= 0:
        return "OUT_OF_STOCK"
    if available < LOW_STOCK_THRESHOLD:
        return "LOW"
    return "OK"


def build_rl_state(
    sku: str,
    available: float,
    forecast: float,
    demand_std: float | None = None,
) -> np.ndarray:
    """Construct the canonical 4D DDQN state: [inventory, forecast, demand_std, sku_norm]."""
    sku_to_id, max_sku_id = get_sku_map_info()
    std_val = float(demand_std) if demand_std is not None else float(recent_demand_std().get(sku, 0.0))
    sku_norm = float(sku_to_id.get(sku, 0) / max_sku_id)
    inv_clamped = max(0.0, min(float(available), 200.0))
    return np.array([inv_clamped, float(forecast), std_val, sku_norm], dtype=np.float32)


def dqn_reorder_decision(
    sku: str,
    available: float,
    forecast: float,
    lead_time_days: int = 7,
    demand_std: float | None = None,
    checkpoint_path: str | None = None,
    allow_fallback: bool = True,
) -> dict:
    """Evaluate replenishment via canonical 4D Double DQN with explicit fallback reporting."""
    status_info = get_dqn_status(checkpoint_path)
    dqn_model = status_info["model"]

    safety_stock = max(MIN_SAFETY_STOCK, forecast * SAFETY_DAYS)
    reorder_point = forecast * lead_time_days + safety_stock
    days_of_supply = round(available / forecast, 1) if forecast > 0 else 999.0
    inv_status = stock_status(available)

    if dqn_model is None:
        if not allow_fallback:
            raise RuntimeError(status_info["error"] or "DDQN model unavailable")
        fb = rule_based_reorder_decision(available, forecast, lead_time_days)
        fb.update({
            "requested_policy": "DQN",
            "policy": "Rule-Based Fallback",
            "decision_source": "Rule-Based Fallback",
            "model_version": None,
            "model_loaded": False,
            "fallback_used": True,
            "fallback_reason": f"{status_info['status']}: {status_info['error']}",
            "dqn_action": None,
            "q_values": None,
        })
        return fb

    try:
        import torch

        state_np = build_rl_state(sku, available, forecast, demand_std=demand_std)
        state = torch.FloatTensor(state_np).unsqueeze(0)
        with torch.no_grad():
            q_vals = dqn_model(state)
            action = int(torch.argmax(q_vals).item())
            q_list = [round(float(q), 2) for q in q_vals[0].tolist()]

        suggested = int(action * 10)
        act_str = "REORDER" if action > 0 else "OK"
        if action > 0:
            reason = (
                f"Double DQN Policy REORDER: Action {action} ({suggested} units), "
                f"Q-value {max(q_list):.2f}, {days_of_supply}d supply"
            )
        else:
            reason = (
                f"Double DQN Policy HOLD: Action 0 (0 units), "
                f"Q-value {max(q_list):.2f}, {days_of_supply}d supply"
            )

        return {
            "reorder_point": round(reorder_point, 2),
            "suggested_order_qty": suggested,
            "days_of_supply": days_of_supply,
            "action": act_str,
            "stock_status": inv_status,
            "requested_policy": "DQN",
            "policy": "Double DQN",
            "decision_source": "Double DQN",
            "model_version": status_info["model_version"],
            "model_loaded": True,
            "fallback_used": False,
            "fallback_reason": None,
            "dqn_action": action,
            "q_values": q_list,
            "recommendation_reason": reason,
        }
    except Exception as exc:
        if not allow_fallback:
            raise RuntimeError(f"DDQN inference_error: {exc}") from exc
        fb = rule_based_reorder_decision(available, forecast, lead_time_days)
        fb.update({
            "requested_policy": "DQN",
            "policy": "Rule-Based Fallback",
            "decision_source": "Rule-Based Fallback",
            "model_version": status_info["model_version"],
            "model_loaded": status_info["model_loaded"],
            "fallback_used": True,
            "fallback_reason": f"inference_error: {exc}",
            "dqn_action": None,
            "q_values": None,
        })
        return fb


def rule_based_reorder_decision(available: float, forecast: float, lead_time_days: int) -> dict:
    """Deterministic Safety Stock & Reorder Point heuristic."""
    safety_stock = max(MIN_SAFETY_STOCK, forecast * SAFETY_DAYS)
    reorder_point = forecast * lead_time_days + safety_stock
    target_stock = reorder_point + forecast * TARGET_COVER_DAYS

    action = "REORDER" if available <= reorder_point else "OK"
    suggested = max(1, math.ceil(target_stock - available)) if action == "REORDER" else 0
    days_of_supply = round(available / forecast, 1) if forecast > 0 else 999.0

    if action == "REORDER":
        reason = (
            f"Below reorder point: {days_of_supply} days of supply "
            f"vs {lead_time_days}d lead time + {SAFETY_DAYS}d safety stock"
        )
    else:
        reason = f"Healthy stock level: {days_of_supply} days of supply"

    return {
        "reorder_point": round(reorder_point, 2),
        "suggested_order_qty": int(suggested),
        "days_of_supply": days_of_supply,
        "action": action,
        "stock_status": stock_status(available),
        "requested_policy": "RULE",
        "policy": "RULE",
        "decision_source": "RULE",
        "model_version": None,
        "model_loaded": False,
        "fallback_used": False,
        "fallback_reason": None,
        "dqn_action": None,
        "q_values": None,
        "recommendation_reason": reason,
    }


def reorder_decision(
    available: float,
    forecast: float,
    lead_time_days: int,
    sku: str | None = None,
    policy: str = "Double DQN",
    allow_fallback: bool = True,
) -> dict:
    """Apply the reorder policy (Double DQN by default, or RULE)."""
    policy_str = str(policy.default) if hasattr(policy, "default") else (str(policy) if policy is not None else "Double DQN")
    p = policy_str.upper()
    if p in ("DQN", "DDQN", "DOUBLE_DQN", "DOUBLE DQN") and sku is not None:
        return dqn_reorder_decision(
            sku, available, forecast, lead_time_days, allow_fallback=allow_fallback
        )
    return rule_based_reorder_decision(available, forecast, lead_time_days)


def build_summary(
    inventory_rows: dict[str, dict],
    feature_df: pd.DataFrame,
    policy: str = "DQN",
) -> list[dict]:
    """Assemble the per-SKU summary the dashboard renders."""
    lead = lead_times()
    forecasts = predict_demand(feature_df)

    rows = []
    for (_, row), forecast in zip(feature_df.iterrows(), forecasts):
        sku = row["sku"]
        inv = inventory_rows.get(sku)
        if inv is None:
            continue

        on_hand = float(inv["on_hand"])
        reserved = float(inv["reserved"])
        available = max(0.0, on_hand - reserved)
        lead_time = lead.get(sku, 7)

        decision = reorder_decision(available, float(forecast), lead_time, sku=sku, policy=policy)

        rows.append({
            "sku": sku,
            "available_inventory": int(available),
            "on_hand": int(on_hand),
            "reserved": int(reserved),
            "forecasted_demand": round(float(forecast), 2),
            "lead_time_days": lead_time,
            "snapshot_date": inv["snapshot_date"],
            **decision,
        })

    return sorted(rows, key=lambda r: r["sku"])


def forecast_for_features(feature_df: pd.DataFrame) -> np.ndarray:
    """Public wrapper so callers outside this module reuse the same pipeline."""
    return predict_demand(feature_df)


COLUMN_ALIASES = {
    "transaction_date": "date",
    "purchase_amount": "revenue",
    "quantity": "qty",
    "product_category": "category",
    "product category": "category",
}


def prepare_uploaded_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise an uploaded dataset into the frame the feature pipeline expects."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    renamed = [COLUMN_ALIASES.get(c.lower(), c) for c in df.columns]
    df.columns = renamed

    if "sku" not in df.columns:
        df["sku"] = df["category"] if "category" in df.columns else "Global_SKU"

    if "qty" not in df.columns and "revenue" in df.columns:
        df["qty"] = 1

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
        df = df.dropna(subset=["date"])

        agg = {}
        if "qty" in df.columns:
            agg["qty"] = "sum"
        if "revenue" in df.columns:
            agg["revenue"] = "sum"
        if agg:
            df = df.groupby(["sku", "date"], as_index=False).agg(agg)
            df = df.sort_values(["sku", "date"])

    return df


def features_from_raw(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Engineer features for an uploaded dataset and keep the latest row per SKU."""
    engineered = engineer_features(raw_df)
    engineered = engineered.sort_values(["sku", "date"])
    latest = engineered.groupby("sku", as_index=False).tail(1).reset_index(drop=True)
    return add_sku_encoding(latest, training_sku_ids())
