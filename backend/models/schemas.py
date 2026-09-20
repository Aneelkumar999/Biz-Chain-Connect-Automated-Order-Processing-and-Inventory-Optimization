from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import date

# Pydantic models for API request/response validation.

class DemandPredictionRequest(BaseModel):
    product_id: str
    target_date: date

class DemandPredictionResponse(BaseModel):
    product_id: str
    target_date: date
    predicted_demand: float

class InventoryDecisionRequest(BaseModel):
    product_id: str
    current_inventory: int
    forecasted_demand: float
    lead_time: int

class InventoryDecisionResponse(BaseModel):
    product_id: str
    recommended_order_quantity: int
    expected_reward: float

class TrainModelRequest(BaseModel):
    model_type: str # 'xgboost' or 'rl'
    epochs: int = 100

class SimulationRequest(BaseModel):
    days: int = 30
    initial_inventory: dict = {}
