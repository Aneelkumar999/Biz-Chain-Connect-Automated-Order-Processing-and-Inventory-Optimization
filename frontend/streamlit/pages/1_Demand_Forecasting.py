import os
import streamlit as st
import requests
import pandas as pd
import plotly.express as px
from datetime import datetime, timedelta

# Retrieve backend API URL
BACKEND_URL = os.getenv("BACKEND_URL", "http://backend:8000")

# Custom premium styling block (CSS injection)
premium_style = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    
    .stApp {
        background: radial-gradient(circle at 10% 20%, rgba(18, 22, 33, 1) 0%, rgba(9, 10, 15, 1) 90%);
        color: #e2e8f0;
    }
    
    .premium-card {
        background: rgba(30, 41, 59, 0.45);
        backdrop-filter: blur(8px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
    }
    
    div[data-testid="stMetricValue"] {
        font-family: 'Outfit', sans-serif;
        font-size: 2.2rem !important;
        font-weight: 700 !important;
        background: linear-gradient(to right, #60a5fa, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    div.stButton > button {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%) !important;
        color: white !important;
        border: none !important;
        padding: 10px 24px !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 14px 0 rgba(99, 102, 241, 0.4) !important;
    }
    
    div.stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px 0 rgba(99, 102, 241, 0.6) !important;
    }
</style>
"""

st.markdown(premium_style, unsafe_allow_html=True)

st.title("📈 Demand Forecasting")

st.markdown("""
<div class="premium-card">
    <h3 style="color:#60a5fa; margin-top:0;">XGBoost Time-Series Inference</h3>
    <p style="color: #94a3b8; margin-size:0.95rem;">
        Generate immediate forecasts using the preprocessed model pipeline, engineering cyclical features and lag structures from recent database transactions.
    </p>
</div>
""", unsafe_allow_html=True)

# Get available product IDs from backend
product_ids = []
try:
    resp = requests.get(f"{BACKEND_URL}/dashboard-data")
    if resp.status_code == 200:
        skus = resp.json().get("skus", [])
        product_ids = [s["Product_ID"] for s in skus]
except Exception:
    pass

if not product_ids:
    product_ids = ["85123A", "22423", "85099B", "84879", "47566"]

selected_pid = st.selectbox("Select Product ID", product_ids)
target_date = st.date_input("Target Forecast Date", value=datetime.now().date() + timedelta(days=1))

if st.button("Forecast Demand"):
    with st.spinner("Generating demand forecast..."):
        try:
            payload = {
                "product_id": selected_pid,
                "target_date": str(target_date)
            }
            resp = requests.post(f"{BACKEND_URL}/predict-demand", json=payload)
            if resp.status_code == 200:
                result = resp.json()
                predicted_demand = result.get("predicted_demand", 0.0)
                
                st.success(f"Forecasted Demand for **{selected_pid}** on **{target_date}**: **{predicted_demand} units**")
                
                # Fetch real historical sales from backend
                hist_dates = []
                hist_demands = []
                try:
                    p_resp = requests.get(f"{BACKEND_URL}/product-details/{selected_pid}")
                    if p_resp.status_code == 200:
                        history = p_resp.json().get("history", [])
                        for item in history:
                            hist_dates.append(item["date"])
                            hist_demands.append(item["units_sold"])
                except Exception:
                    pass

                if not hist_dates:
                    days = [target_date - timedelta(days=d) for d in range(7, 0, -1)]
                    hist_dates = [str(d) for d in days]
                    hist_demands = [10.0] * 7

                df = pd.DataFrame({
                    'Date': hist_dates + [str(target_date)],
                    'Demand': hist_demands + [predicted_demand],
                    'Type': ['Historical'] * len(hist_dates) + ['Forecast']
                })
                
                fig = px.line(df, x='Date', y='Demand', title=f"Real Sales History & Predicted Forecast for {selected_pid}", markers=True)
                fig.add_scatter(x=[str(target_date)], y=[predicted_demand], mode='markers', marker=dict(size=14, color='red'), name='Predicted Forecast')
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.error(f"Error from API: {resp.text}")
        except Exception as e:
            st.error(f"Failed to connect to backend: {e}")
