import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import logging
from typing import Tuple, Dict

# Purpose: Train XGBoost Regressor for demand forecasting.
# Why: XGBoost is highly efficient for tabular time-series data and supports early stopping to prevent overfitting.

logger = logging.getLogger(__name__)

def wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true))

class DemandForecaster:
    def __init__(self, model_save_path: str = 'xgboost_model.pkl'):
        self.model_save_path = model_save_path
        self.model = None

    def prepare_data(self, df: pd.DataFrame, target: str = 'Units_Sold') -> Tuple[pd.DataFrame, pd.Series]:
        exclude = [target, 'Order_Date', 'Product_ID', 'Product_Name']
        num_cols = [c for c in df.columns if c not in exclude and df[c].dtype in ['float64', 'int64', 'int32', 'float32']]
        X = df[num_cols]
        y = df[target]
        return X, y

    def train(self, X: pd.DataFrame, y: pd.Series):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)
        
        base_model = xgb.XGBRegressor(objective='reg:squarederror', random_state=42)
        params = {
            'n_estimators': [100, 200, 500],
            'learning_rate': [0.01, 0.05, 0.1],
            'max_depth': [3, 5, 7],
            'subsample': [0.8, 1.0]
        }
        
        search = RandomizedSearchCV(base_model, param_distributions=params, n_iter=5, cv=3, random_state=42)
        search.fit(X_train, y_train)
        
        self.model = xgb.XGBRegressor(**search.best_params_, objective='reg:squarederror')
        self.model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
        
        return X_test, y_test

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        y_pred = self.model.predict(X_test)
        metrics = {
            'MAE': mean_absolute_error(y_test, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
            'R2': r2_score(y_test, y_pred),
            'WMAPE': wmape(y_test.values, y_pred)
        }
        self._generate_plots(X_test, y_test, y_pred)
        return metrics

    def _generate_plots(self, X_test, y_true, y_pred):
        os.makedirs('plots', exist_ok=True)
        
        # Actual vs Forecast
        plt.figure(figsize=(10, 5))
        plt.plot(y_true.values[:100], label='Actual')
        plt.plot(y_pred[:100], label='Forecast')
        plt.legend()
        plt.title('Actual vs Forecasted Demand')
        plt.savefig('plots/actual_vs_forecast.png')
        plt.close()

        # Feature Importance
        plt.figure(figsize=(10, 8))
        xgb.plot_importance(self.model)
        plt.savefig('plots/feature_importance.png')
        plt.close()

    def save_model(self):
        joblib.dump(self.model, self.model_save_path)
