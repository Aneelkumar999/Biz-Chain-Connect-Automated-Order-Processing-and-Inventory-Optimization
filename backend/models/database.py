import uuid
from sqlalchemy import Column, String, Integer, Float, DECIMAL, Date, DateTime, Boolean, ForeignKey, Index
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.sql import func
from backend.utils.db import Base

class User(Base):
    __tablename__ = "users"
    
    user_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    username = Column(String(50), unique=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(20), nullable=False, default="viewer")
    created_at = Column(DateTime, server_default=func.now())

class Product(Base):
    __tablename__ = "products"
    
    product_id = Column(String(50), primary_key=True)
    product_name = Column(String(100), nullable=False)
    category = Column(String(50))
    lead_time = Column(Integer, nullable=False, default=1)
    holding_cost = Column(Float, nullable=False, default=0.1)
    stockout_penalty = Column(Float, nullable=False, default=10.0)
    created_at = Column(DateTime, server_default=func.now())

class Order(Base):
    __tablename__ = "orders"
    
    order_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    order_date = Column(Date, nullable=False)
    product_id = Column(String(50), ForeignKey("products.product_id"))
    units_sold = Column(Integer, nullable=False)
    price = Column(Float, nullable=False)
    discount = Column(Float, default=0.0)
    seasonal_flag = Column(Boolean, default=False)
    region = Column(String(50))
    customer_type = Column(String(50))
    created_at = Column(DateTime, server_default=func.now())

class Inventory(Base):
    __tablename__ = "inventory"
    
    inventory_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    product_id = Column(String(50), ForeignKey("products.product_id"))
    record_date = Column(Date, nullable=False)
    inventory_level = Column(Integer, nullable=False)
    created_at = Column(DateTime, server_default=func.now())

class Forecast(Base):
    __tablename__ = "forecasts"
    
    forecast_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    product_id = Column(String(50), ForeignKey("products.product_id"))
    forecast_date = Column(Date, nullable=False)
    predicted_demand = Column(Float, nullable=False)
    model_version = Column(String(50))
    created_at = Column(DateTime, server_default=func.now())

class RLDecision(Base):
    __tablename__ = "rl_decisions"
    
    decision_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    product_id = Column(String(50), ForeignKey("products.product_id"))
    decision_date = Column(Date, nullable=False)
    current_inventory = Column(Integer, nullable=False)
    forecasted_demand = Column(Float, nullable=False)
    recommended_order_quantity = Column(Integer, nullable=False)
    expected_reward = Column(Float)
    is_executed = Column(Boolean, default=False)
    created_at = Column(DateTime, server_default=func.now())

# Indexing for high-performance retrieval
Index("idx_orders_date", Order.order_date)
Index("idx_forecasts_date", Forecast.forecast_date)
Index("idx_inventory_date", Inventory.record_date)
