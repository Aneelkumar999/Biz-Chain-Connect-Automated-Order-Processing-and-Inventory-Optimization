"""Production XGBoost demand forecasting loader and cached predictor."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import xgboost as xgb

from src.feature_engineering import MODEL_FEATURES

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_V2_FILE = BASE_DIR / "models" / "xgb_model_v2.joblib"
METADATA_V2_FILE = BASE_DIR / "models" / "xgb_metadata_v2.json"
LEGACY_MODEL_FILE = BASE_DIR / "models" / "xgb_model.joblib"

_MODELS = None
_MODEL_INFO: dict = {}


def load_models(model_path: Path | None = None):
    """Load the versioned v2 XGBoost ensemble (falling back to legacy if needed)."""
    global _MODELS, _MODEL_INFO
    if _MODELS is None or model_path is not None:
        target = model_path or (MODEL_V2_FILE if MODEL_V2_FILE.exists() else LEGACY_MODEL_FILE)
        if not target.exists():
            raise FileNotFoundError(f"Model file not found: {target}")

        loaded = joblib.load(target)
        if isinstance(loaded, dict):
            models = loaded["model"]
            _MODEL_INFO = {
                "features": loaded.get("features", MODEL_FEATURES),
                "sku_ids": loaded.get("sku_ids", {}),
                "target_transform": loaded.get("target_transform", "log1p"),
                "objective": loaded.get("objective", "reg:squarederror"),
                "model_version": loaded.get("model_version", "legacy"),
            }
        else:
            models = loaded
            _MODEL_INFO = {
                "features": MODEL_FEATURES,
                "sku_ids": {},
                "target_transform": "log1p",
                "objective": "reg:squarederror",
                "model_version": "legacy",
            }

        if not isinstance(models, list):
            models = [models]
        _MODELS = models

    return _MODELS


def get_model_metadata() -> dict:
    """Return metadata for the currently loaded forecasting model."""
    if METADATA_V2_FILE.exists():
        with open(METADATA_V2_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    load_models()
    return dict(_MODEL_INFO)


@lru_cache(maxsize=10000)
def cached_predict_demand(features_tuple: tuple[float, ...]) -> float:
    """Predict daily average demand (units/day) for a 27-feature tuple."""
    models = load_models()
    expected_features = _MODEL_INFO.get("features", MODEL_FEATURES)
    if len(features_tuple) != len(expected_features):
        raise ValueError(
            f"Expected {len(expected_features)} features ({expected_features}), "
            f"got {len(features_tuple)}"
        )

    input_features = np.array(features_tuple, dtype=np.float32).reshape(1, -1)
    dmat = xgb.DMatrix(input_features, feature_names=expected_features)

    raw_pred = float(np.mean([m.predict(dmat)[0] for m in models]))
    if _MODEL_INFO.get("target_transform", "log1p") == "log1p":
        pred = float(np.expm1(raw_pred))
    else:
        pred = raw_pred

    return max(0.0, pred)
