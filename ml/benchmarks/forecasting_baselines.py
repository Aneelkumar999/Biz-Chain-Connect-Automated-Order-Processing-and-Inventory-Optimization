import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
import logging

logger = logging.getLogger(__name__)

class ForecastingBenchmark:
    """
    Evaluates ML and statistical forecasting baselines on preprocessed time-series data.
    """
    def __init__(self):
        self.models = {
            'XGBoost (Proposed)': XGBRegressor(n_estimators=100, learning_rate=0.05, max_depth=6, random_state=42),
            'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42),
            'Ridge Regression': Ridge(alpha=1.0, random_state=42)
        }

    def evaluate_all(self, X_train, y_train, X_test, y_test):
        results = {}
        
        # 1. Evaluate Machine Learning Models
        for name, model in self.models.items():
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            preds = np.maximum(0, preds) # non-negative demand constraint
            
            rmse = np.sqrt(mean_squared_error(y_test, preds))
            mae = mean_absolute_error(y_test, preds)
            mape = np.mean(np.abs((y_test - preds) / np.maximum(1.0, y_test))) * 100.0
            r2 = r2_score(y_test, preds)
            
            results[name] = {
                'RMSE': float(round(rmse, 4)),
                'MAE': float(round(mae, 4)),
                'MAPE (%)': float(round(mape, 2)),
                'R2': float(round(r2, 4))
            }

        # 2. Evaluate Naïve Historical Mean Baseline
        naive_preds = np.full_like(y_test, fill_value=np.mean(y_train))
        rmse_naive = np.sqrt(mean_squared_error(y_test, naive_preds))
        mae_naive = mean_absolute_error(y_test, naive_preds)
        mape_naive = np.mean(np.abs((y_test - naive_preds) / np.maximum(1.0, y_test))) * 100.0
        r2_naive = r2_score(y_test, naive_preds)
        
        results['Historical Naïve Mean'] = {
            'RMSE': float(round(rmse_naive, 4)),
            'MAE': float(round(mae_naive, 4)),
            'MAPE (%)': float(round(mape_naive, 2)),
            'R2': float(round(r2_naive, 4))
        }
        
        return pd.DataFrame(results).T
