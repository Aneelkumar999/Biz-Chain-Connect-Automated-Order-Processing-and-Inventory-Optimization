"""Feature engineering for the demand-forecasting pipeline.

The recipe here is the one the XGBoost model was trained on; the columns and
their order must stay in sync with ``train_xgb.MODEL_FEATURES``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BASE_COLUMNS = ["date", "sku", "qty", "revenue", "qty_online", "qty_retail", "order_count"]

MODEL_FEATURES = [
    "sku_id", "lag_1", "lag_7", "lag_14", "lag_21", "lag_28",
    "roll_3_mean", "roll_7_mean", "roll_14_mean", "roll_28_mean",
    "roll_3_std", "roll_7_std", "roll_14_std",
    "ema_7", "ema_14", "ema_28",
    "revenue_lag_1", "price_ratio", "vol_ratio",
    "trend_ratio_7_28", "diff_7_14", "diff_1",
    "dow_sin", "dow_cos", "month", "day", "weekend",
]

TARGET_COLUMN = "target_7"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Expand a daily per-SKU sales frame into the model's feature space.

    ``df`` needs the columns in ``BASE_COLUMNS``; missing channel/revenue
    columns are derived from ``qty`` so raw sales uploads work unchanged.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["sku", "date"]).reset_index(drop=True)

    df["qty"] = pd.to_numeric(df["qty"], errors="coerce").fillna(0).astype(float)
    if "revenue" not in df.columns:
        df["revenue"] = 0.0
    if "qty_online" not in df.columns:
        df["qty_online"] = df["qty"]
    if "qty_retail" not in df.columns:
        df["qty_retail"] = 0.0
    if "order_count" not in df.columns:
        df["order_count"] = df.groupby("sku")["qty"].transform(lambda s: (s > 0).astype(float))

    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["weekend"] = (df["dow"] >= 5).astype(int)

    df["avg_unit_price"] = df["revenue"] / (df["qty"].replace(0, 1))
    df.loc[df["qty"] == 0, "avg_unit_price"] = 0.0

    df["online_ratio"] = df["qty_online"] / (df["qty"].replace(0, 1))
    df.loc[df["qty"] == 0, "online_ratio"] = 0.0

    grouped_qty = df.groupby("sku")["qty"]

    for lag in (1, 2, 3, 4, 5, 6, 7, 14, 21, 28):
        df[f"lag_{lag}"] = grouped_qty.shift(lag)

    # Compute rolling statistics and EMAs strictly within each SKU using past-only (shift(1)) values.
    for window in (3, 7, 14, 28):
        df[f"roll_{window}_mean"] = grouped_qty.transform(
            lambda s, w=window: s.shift(1).rolling(w).mean()
        )
        df[f"roll_{window}_std"] = grouped_qty.transform(
            lambda s, w=window: s.shift(1).rolling(w).std()
        )

    df["roll_7_max"] = grouped_qty.transform(lambda s: s.shift(1).rolling(7).max())
    df["roll_7_min"] = grouped_qty.transform(lambda s: s.shift(1).rolling(7).min())

    for span in (7, 14, 28):
        df[f"ema_{span}"] = grouped_qty.transform(
            lambda s, sp=span: s.shift(1).ewm(span=sp, adjust=False).mean()
        )

    grouped_rev = df.groupby("sku")["revenue"]
    df["revenue_lag_1"] = grouped_rev.shift(1)
    df["revenue_roll_7_std"] = grouped_rev.transform(lambda s: s.shift(1).rolling(7).std())

    # Use lagged unit price and lagged 7-day rolling price to prevent same-day leakage.
    grouped_price = df.groupby("sku")["avg_unit_price"]
    avg_unit_price_lag_1 = grouped_price.shift(1)
    df["price_roll_7"] = grouped_price.transform(lambda s: s.shift(1).rolling(7).mean())
    df["price_ratio"] = np.where(
        df["price_roll_7"] > 0,
        avg_unit_price_lag_1 / (df["price_roll_7"] + 1e-6),
        0.0,
    )
    df["price_change_7"] = avg_unit_price_lag_1 - df["price_roll_7"]

    df["vol_ratio"] = df["roll_3_std"] / (df["roll_14_std"] + 1e-6)

    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)
    df["week_sin"] = np.sin(2 * np.pi * df["week_of_year"] / 53)
    df["week_cos"] = np.cos(2 * np.pi * df["week_of_year"] / 53)

    df["trend_ratio_7_28"] = df["roll_7_mean"] / (df["roll_28_mean"] + 1e-6)
    df["diff_7_14"] = df["roll_7_mean"] - df["roll_14_mean"]
    df["diff_1"] = grouped_qty.shift(1) - grouped_qty.shift(2)

    # Target: 7-day future average daily demand (units/day) over [t+1, ..., t+7] within each SKU.
    df[TARGET_COLUMN] = grouped_qty.transform(
        lambda s: sum(s.shift(-k) for k in range(1, 8)) / 7.0
    )

    return df


def build_sku_mapping(skus) -> dict[str, int]:
    """Build a deterministic alphabetical SKU-to-integer mapping for all SKUs."""
    unique_skus = sorted(pd.Series(skus).dropna().astype(str).unique())
    return {sku: idx for idx, sku in enumerate(unique_skus)}


def add_sku_encoding(df: pd.DataFrame, sku_ids: dict[str, int]) -> pd.DataFrame:
    """Attach the categorical ``sku_id`` used at training time."""
    df = df.copy()
    df["sku_id"] = df["sku"].map(sku_ids).fillna(-1.0)
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)
    return df


def model_matrix(df: pd.DataFrame) -> np.ndarray:
    """Build the feature matrix in the exact column order the model expects."""
    missing = [c for c in MODEL_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing model features: {missing}")
    return df[MODEL_FEATURES].astype(np.float32).values
