import pandas as pd
import numpy as np
import os
import joblib
import torch
from ml.preprocessing.pipeline import DataPreprocessor
from ml.xgboost.train import DemandForecaster
from ml.rl.agent import DoubleDQNAgent, train_agent
from ml.rl.environment import InventoryEnv

# Configuration
DATA_PATH = 'datasets/archive/data.csv'
XGB_MODEL_PATH = 'xgboost_model.pkl'
RL_MODEL_PATH = 'rl_model.pth'

def load_and_map_data(path):
    print(f"Loading data from {path}...")
    df = pd.read_csv(path, encoding='ISO-8859-1')
    
    # Mapping Online Retail dataset to project schema
    mapping = {
        'StockCode': 'Product_ID',
        'Quantity': 'Units_Sold',
        'InvoiceDate': 'Order_Date',
        'Description': 'Product_Name',
        'Country': 'Region',
        'CustomerID': 'Customer_Type'
    }
    df = df.rename(columns=mapping)
    
    # Preprocessing
    df['Order_Date'] = pd.to_datetime(df['Order_Date'])
    df['Units_Sold'] = df['Units_Sold'].astype(float)
    df = df[df['Units_Sold'] > 0] # Remove returns
    
    # Add missing Category column
    df['Category'] = 'General'
    
    # Fill Customer_Type
    df['Customer_Type'] = df['Customer_Type'].fillna('Unknown').astype(str)
    
    # Select only required columns for pipeline
    required_cols = ['Product_ID', 'Units_Sold', 'Order_Date', 'Product_Name', 'Region', 'Customer_Type', 'Category']
    df = df[required_cols]
    
    return df

def main():
    # 1. Load and Map Data
    df = load_and_map_data(DATA_PATH)
    
    # Use a subset for faster training
    # Taking top 3 products by volume and taking the first 1500 records to keep it fast
    top_products = df.groupby('Product_ID')['Units_Sold'].sum().nlargest(100).index
    df_subset = df[df['Product_ID'].isin(top_products)].reset_index(drop=True)
    
    print(f"Processing data for top products subset: {len(df_subset)} rows")

    # 2. Preprocess for XGBoost
    preprocessor = DataPreprocessor()
    df_preprocessed = preprocessor.fit_transform(df_subset)
    joblib.dump(preprocessor, 'preprocessor.pkl')
    
    # 3. Train XGBoost
    forecaster = DemandForecaster(model_save_path=XGB_MODEL_PATH)
    X, y = forecaster.prepare_data(df_preprocessed)
    print("Training XGBoost...")
    X_test, y_test = forecaster.train(X, y)
    metrics = forecaster.evaluate(X_test, y_test)
    print(f"XGBoost Metrics: {metrics}")
    forecaster.save_model()
    
    # 4. Prepare data for RL
    # We need a dataframe with Forecasted_Demand, Category, Historical_Sales, Actual_Demand
    df_rl = df_preprocessed.copy()
    df_rl['Forecasted_Demand'] = forecaster.model.predict(X)
    df_rl['Actual_Demand'] = y.values
    df_rl['Historical_Sales'] = df_rl['Units_Sold']
    
    # 5. Train RL Agent
    print("Training RL Agent...")
    env_config = {
        'initial_inventory': 100,
        'lead_time': 2,
        'holding_cost': 0.1,
        'stockout_cost': 10.0,
        'ordering_cost': 5.0
    }
    env = InventoryEnv(df_rl, env_config)
    agent = DoubleDQNAgent(state_dim=env.n_states, action_dim=len(env.action_space))
    
    # Fast episodes for demonstration
    train_agent(env, agent, episodes=10)
    agent.save(RL_MODEL_PATH)
    print("RL Agent trained and saved.")

if __name__ == "__main__":
    main()
