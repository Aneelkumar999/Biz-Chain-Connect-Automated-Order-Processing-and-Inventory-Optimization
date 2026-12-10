"""Canonical 53-SKU integer encoding aligned with Phase 1 model metadata."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.feature_engineering import build_sku_mapping
from src.xgb_forecast import get_model_metadata

CUR_FILE = Path(__file__).resolve()
PROJECT_ROOT = CUR_FILE.parent.parent
DAILY_DATA_PATH = PROJECT_ROOT / "data" / "features" / "features_daily_by_sku.csv"


def load_sku_map():
    """Return ``(sku_to_id, id_to_sku, max_id)`` for all canonical SKUs."""
    meta = get_model_metadata()
    sku_to_id = meta.get("sku_ids") or {}
    if not sku_to_id:
        df = pd.read_csv(DAILY_DATA_PATH, usecols=["sku"])
        sku_to_id = build_sku_mapping(df["sku"])
    id_to_sku = {i: sku for sku, i in sku_to_id.items()}
    max_id = max(sku_to_id.values()) if sku_to_id else 1
    return sku_to_id, id_to_sku, max_id
