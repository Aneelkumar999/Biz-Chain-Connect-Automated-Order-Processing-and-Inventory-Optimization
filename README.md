# Biz Chain Connect

AI-Driven Framework Integrating XGBoost Demand Forecasting and Double DQN Reinforcement Learning for Intelligent Inventory Optimization.

## Project Structure
- `backend/`: FastAPI application and Pydantic models.
- `ml/`: Preprocessing pipeline, XGBoost training, and Double DQN agent.
- `frontend/`: Streamlit dashboard with multi-page navigation.
- `database/`: PostgreSQL schema.
- `deployment/`: Kubernetes and CI/CD configurations.

## Features
- **XGBoost Forecasting**: Predicts demand with features like lags, rolling stats, and cyclical time encoding.
- **Double DQN Agent**: Optimizes reorder quantities (0, 10, 20, 50, 100) to minimize costs.
- **Interactive Dashboard**: KPI monitoring, analytics, and model management.

## Getting Started
1. Install dependencies: `pip install -r requirements.txt`
2. Start the system: `docker-compose up --build`
3. Access Frontend: `http://localhost:8501`
4. Access Backend API: `http://localhost:8000/docs`

## Design Decisions
- **Double DQN**: Used to reduce overestimation bias in Q-learning for more stable inventory policies.
- **Cyclical Encoding**: Applied to Month/Weekday to help XGBoost understand temporal periodicity.
- **Surgical API**: FastAPI endpoints separate forecasting from optimization for modular scaling.
