import numpy as np
from functools import lru_cache

from src.feature_engineering import MODEL_FEATURES
from src.inventory_service import latest_feature_rows, recent_demand_std


@lru_cache(maxsize=1024)
def get_latest_features_for_sku(sku: str):
    """Return the 27 model features and the demand std-dev for ``sku``."""
    rows = latest_feature_rows()
    match = rows[rows["sku"] == sku]
    if match.empty:
        return np.zeros(len(MODEL_FEATURES), dtype=np.float32), 0.0

    feat_vec = match.iloc[-1][MODEL_FEATURES].astype(np.float32).values
    return feat_vec, recent_demand_std().get(sku, 0.0)
