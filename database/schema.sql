-- Purpose: Define the relational database schema for Biz Chain Connect.
-- Best Practice: Use UUIDs for unique identification and explicit constraints for data integrity.

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Users for dashboard access control
CREATE TABLE Users (
    user_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    username VARCHAR(50) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    role VARCHAR(20) NOT NULL DEFAULT 'viewer',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Product metadata
CREATE TABLE Products (
    product_id VARCHAR(50) PRIMARY KEY,
    product_name VARCHAR(100) NOT NULL,
    category VARCHAR(50),
    lead_time INT NOT NULL DEFAULT 1,
    holding_cost DECIMAL(10, 2) NOT NULL,
    stockout_penalty DECIMAL(10, 2) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Historical orders/sales data
CREATE TABLE Orders (
    order_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    order_date DATE NOT NULL,
    product_id VARCHAR(50) REFERENCES Products(product_id),
    units_sold INT NOT NULL,
    price DECIMAL(10, 2) NOT NULL,
    discount DECIMAL(5, 2) DEFAULT 0.00,
    seasonal_flag BOOLEAN DEFAULT FALSE,
    region VARCHAR(50),
    customer_type VARCHAR(50),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Inventory snapshots
CREATE TABLE Inventory (
    inventory_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    product_id VARCHAR(50) REFERENCES Products(product_id),
    record_date DATE NOT NULL,
    inventory_level INT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(product_id, record_date)
);

-- Demand Forecasts
CREATE TABLE Forecasts (
    forecast_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    product_id VARCHAR(50) REFERENCES Products(product_id),
    forecast_date DATE NOT NULL,
    predicted_demand FLOAT NOT NULL,
    model_version VARCHAR(50),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(product_id, forecast_date)
);

-- RL Decision tracking
CREATE TABLE RL_Decisions (
    decision_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    product_id VARCHAR(50) REFERENCES Products(product_id),
    decision_date DATE NOT NULL,
    current_inventory INT NOT NULL,
    forecasted_demand FLOAT NOT NULL,
    recommended_order_quantity INT NOT NULL,
    expected_reward FLOAT,
    is_executed BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Performance indices
CREATE INDEX idx_orders_date ON Orders(order_date);
CREATE INDEX idx_forecasts_date ON Forecasts(forecast_date);
CREATE INDEX idx_inventory_date ON Inventory(record_date);
