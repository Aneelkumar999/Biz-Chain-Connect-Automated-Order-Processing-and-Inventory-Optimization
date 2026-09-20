import pandas as pd
import numpy as np
import joblib
import logging

# Purpose: Load the trained XGBoost model and perform demand forecasting for given inputs.
# Why: Separating prediction logic from training logic allows lightweight inference containers/endpoints.
# Best Practice: We cache the loaded model in memory to prevent repeated disk I/O on every API call.

logger = logging.getLogger(__name__)

class DemandPredictor:
    def __init__(self, model_path: str = 'xgboost_model.pkl'):
        self.model_path = model_path
        self.model = None
        self._load_model()

    def _load_model(self):
        """Load the serialized model from disk."""
        try:
            self.model = joblib.load(self.model_path)
            logger.info(f"Model loaded successfully from {self.model_path}")
        except FileNotFoundError:
            logger.error(f"Model file not found at {self.model_path}")
            # Raise or handle depending on whether we want to fail fast.
            raise

    def predict(self, input_features: pd.DataFrame) -> np.ndarray:
        """
        Run inference using the loaded model.
        Expects input_features to be already preprocessed.
        """
        if self.model is None:
            raise ValueError("Model is not loaded.")
        
        # Ensure input features match model's expected features
        expected_features = self.model.feature_names_in_
        missing = [f for f in expected_features if f not in input_features.columns]
        if missing:
            raise ValueError(f"Missing required features for prediction: {missing}")
            
        predictions = self.model.predict(input_features[expected_features])
        return predictions
