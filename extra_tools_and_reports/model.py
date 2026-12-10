from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
import joblib
import sys

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.xgb_forecast import cached_predict_demand
from src.feature_engineering import MODEL_FEATURES

MODEL_FILE = PROJECT_ROOT / "models" / "xgb_model.joblib"

if __name__ == "__main__":
    print(f"Loading XGBoost model from: {MODEL_FILE}")
    loaded = joblib.load(MODEL_FILE)
    models = loaded["model"] if isinstance(loaded, dict) else loaded
    if not isinstance(models, list):
        models = [models]
    print(f"Loaded ensemble of {len(models)} booster(s). Expected features: {len(MODEL_FEATURES)}")

    # Sample inference with 27 dummy features
    sample_features = tuple([0.0] * len(MODEL_FEATURES))
    pred = cached_predict_demand(sample_features)
    print(f"Sample prediction on zero-features vector: {pred:.2f} units")
