"""Inventory and demand services backing the FastAPI layer."""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from src.feature_engineering import (
    MODEL_FEATURES,
    add_sku_encoding,
    engineer_features,
    model_matrix,
)

BASE_DIR = Path(__file__).resolve().parent.parent
FEATURE_FILE = BASE_DIR / "data" / "features" / "Time series features_ml.csv"
INVENTORY_FILE = BASE_DIR / "data" / "inventory.csv"
PRODUCT_FILE = BASE_DIR / "data" / "product_master.csv"
MODEL_FILE = BASE_DIR / "models" / "xgb_model.joblib"
DQN_MODEL_FILE = BASE_DIR / "models" / "dqn_model.pt"

# The model only ever saw SKUs whose 7-day-ahead demand cleared this floor.
TRAIN_TARGET_FLOOR = 12

SAFETY_DAYS = 7
MIN_SAFETY_STOCK = 50
TARGET_COVER_DAYS = 30
LOW_STOCK_THRESHOLD = 20


@lru_cache(maxsize=1)
def load_ensemble():
    """Load the XGBoost ensemble (one booster per training seed)."""
    loaded = joblib.load(MODEL_FILE)
    models = loaded["model"] if isinstance(loaded, dict) else loaded
    return list(models) if isinstance(models, list) else [models]


@lru_cache(maxsize=1)
def training_sku_ids() -> dict[str, int]:
    """Reproduce the categorical SKU encoding used at training time.

    ``train_xgb.py`` filters on ``target_7`` before encoding, so SKUs that never
    clear the demand floor have no code and are served with ``-1``.
    """
    df = pd.read_csv(FEATURE_FILE, usecols=["sku", "target_7"])
    kept = df[df["target_7"] > TRAIN_TARGET_FLOOR]
    skus = sorted(kept["sku"].unique())
    return {sku: i for i, sku in enumerate(skus)}


@lru_cache(maxsize=1)
def latest_feature_rows() -> pd.DataFrame:
    """Most recent engineered feature row per SKU."""
    df = pd.read_csv(FEATURE_FILE)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["sku", "date"])
    latest = df.groupby("sku", as_index=False).tail(1).reset_index(drop=True)
    return add_sku_encoding(latest, training_sku_ids())


@lru_cache(maxsize=1)
def recent_demand_std() -> dict[str, float]:
    """Standard deviation of the last 14 days of demand, per SKU."""
    df = pd.read_csv(FEATURE_FILE, usecols=["sku", "date", "qty"])
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["sku", "date"])
    recent = df.groupby("sku").tail(14)
    return {sku: float(g["qty"].std() or 0.0) for sku, g in recent.groupby("sku")}


def predict_demand(feature_df: pd.DataFrame) -> np.ndarray:
    """Predict daily demand (units/day) for each row of ``feature_df``.

    The ensemble is trained on ``log1p`` of a smoothed demand target, so the
    log-space average is inverted back to units.
    """
    matrix = model_matrix(feature_df)
    dmat = xgb.DMatrix(matrix)
    models = load_ensemble()
    log_preds = np.mean([m.predict(dmat) for m in models], axis=0)
    return np.maximum(0.0, np.expm1(log_preds))


@lru_cache(maxsize=1)
def lead_times() -> dict[str, int]:
    """Supplier lead time per SKU, in days."""
    df = pd.read_csv(PRODUCT_FILE, usecols=["sku", "lead_time_days"])
    return {row.sku: int(row.lead_time_days) for row in df.itertuples()}


@lru_cache(maxsize=1)
def load_dqn_model():
    """Load the trained PyTorch Double Deep Q-Network (Option B) model."""
    target_file = DQN_MODEL_FILE
    if not target_file.exists():
        target_file = BASE_DIR / "models" / "double_dqn_model.pt"
    if not target_file.exists():
        return None
    try:
        import torch
        from src.dqn_agent import DoubleDQN

        model = DoubleDQN(state_dim=4, action_dim=6)
        state_dict = torch.load(target_file, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        model.eval()
        return model
    except Exception as e:
        print(f"Warning: Double DQN model could not be loaded ({e}), using rule fallback.")
        return None


@lru_cache(maxsize=1)
def get_sku_map_info():
    """Mapping of SKU name to integer code and maximum code for normalization."""
    try:
        from src.sku_encoder import load_sku_map
        sku_to_id, _, max_sku_id = load_sku_map()
        return sku_to_id, max(1, max_sku_id)
    except Exception:
        return {}, 1


def stock_status(available: float) -> str:
    """Absolute stock level of a SKU, independent of the reorder decision."""
    if available <= 0:
        return "OUT_OF_STOCK"
    if available < LOW_STOCK_THRESHOLD:
        return "LOW"
    return "OK"


def dqn_reorder_decision(
    sku: str,
    available: float,
    forecast: float,
    lead_time_days: int = 7,
    demand_std: float | None = None,
) -> dict:
    """Evaluate replenishment via Option B: Deep Q-Network Reinforcement Learning."""
    dqn_model = load_dqn_model()
    safety_stock = max(MIN_SAFETY_STOCK, forecast * SAFETY_DAYS)
    reorder_point = forecast * lead_time_days + safety_stock
    target_stock = reorder_point + forecast * TARGET_COVER_DAYS
    days_of_supply = round(available / forecast, 1) if forecast > 0 else 999.0
    status = stock_status(available)

    if dqn_model is None:
        # Fallback to Option A if DQN is unavailable
        return rule_based_reorder_decision(available, forecast, lead_time_days)

    try:
        import torch

        sku_to_id, max_sku_id = get_sku_map_info()
        std_val = float(demand_std) if demand_std is not None else float(recent_demand_std().get(sku, 0.0))
        sku_norm = float(sku_to_id.get(sku, 0) / max_sku_id)

        # 4-dimensional state: [inventory, forecast, demand_std, sku_id_norm]
        # Inventory is clamped to 200.0 to match the InventoryEnv observation space Box(low=0, high=200)
        inv_clamped = max(0.0, min(float(available), 200.0))
        state = torch.FloatTensor([inv_clamped, float(forecast), std_val, sku_norm]).unsqueeze(0)
        with torch.no_grad():
            q_vals = dqn_model(state)
            action = int(torch.argmax(q_vals).item())
            q_list = [round(float(q), 2) for q in q_vals[0].tolist()]

        if action > 0:
            act_str = "REORDER"
            # Double DQN action scaled batch vs target deficit
            suggested = max(action * 10, math.ceil(max(1.0, target_stock - available)))
            reason = (
                f"Double DQN Agent Policy REORDER: Action {action} (batch {action * 10}u), "
                f"Q-value {max(q_list):.1f}, {days_of_supply}d supply"
            )
        else:
            act_str = "OK"
            suggested = 0
            reason = f"Double DQN Agent Policy HOLD: Action 0 (holding cost optimal), {days_of_supply}d supply"

        return {
            "reorder_point": round(reorder_point, 2),
            "suggested_order_qty": int(suggested),
            "days_of_supply": days_of_supply,
            "action": act_str,
            "stock_status": status,
            "policy": "Double DQN",
            "dqn_action": action,
            "q_values": q_list,
            "recommendation_reason": reason,
        }
    except Exception as e:
        fallback = rule_based_reorder_decision(available, forecast, lead_time_days)
        fallback["policy"] = "RULE (Fallback)"
        return fallback


def rule_based_reorder_decision(available: float, forecast: float, lead_time_days: int) -> dict:
    """Option A: Deterministic Safety Stock & Reorder Point heuristic."""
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
        "policy": "RULE",
        "recommendation_reason": reason,
    }


def reorder_decision(
    available: float,
    forecast: float,
    lead_time_days: int,
    sku: str | None = None,
    policy: str = "Double DQN",
) -> dict:
    """Apply the reorder policy (Option B: Double DQN by default, Option A: RULE as fallback/comparison)."""
    if hasattr(policy, "default"):
        policy_str = str(policy.default)
    else:
        policy_str = str(policy) if policy is not None else "Double DQN"
    p = policy_str.upper()
    if p in ("DQN", "DDQN", "DOUBLE_DQN", "DOUBLE DQN") and sku is not None:
        return dqn_reorder_decision(sku, available, forecast, lead_time_days)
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
    """Normalise an uploaded dataset into the frame the feature pipeline expects.

    Accepts common e-commerce column names and collapses raw transactions into
    one row per SKU and day before features are engineered.
    """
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
