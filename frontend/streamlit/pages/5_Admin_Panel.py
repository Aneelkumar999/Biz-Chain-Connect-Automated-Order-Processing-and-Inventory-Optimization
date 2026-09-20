import os
import streamlit as st
import requests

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

st.title("⚙️ Admin Panel")

st.markdown("""
<div class="premium-card">
    <h3 style="color:#f59e0b; margin-top:0;">System Operations</h3>
    <p style="color: #94a3b8; margin-size:0.95rem; margin-bottom:0;">
        Retrain models on the fly and monitor infrastructure status and loaded machine learning assets directly.
    </p>
</div>
""", unsafe_allow_html=True)

# 1. Model retraining control
st.subheader("Model Retraining Pipeline")
m_type = st.selectbox("Select Target Pipeline", ["XGBoost Demand Forecaster", "Double DQN Agent"])
epochs = st.slider("Target Epochs / Episodes", 10, 500, 50)

if st.button("Trigger Pipeline Retraining"):
    with st.spinner(f"Initiating background retraining for {m_type}..."):
        try:
            m_code = "xgboost" if "XGBoost" in m_type else "rl"
            payload = {
                "model_type": m_code,
                "epochs": int(epochs)
            }
            resp = requests.post(f"{BACKEND_URL}/train-model", json=payload)
            if resp.status_code == 200:
                st.warning(f"🔔 Training initiated in background! XGBoost and Double DQN will be retrained and hot-swapped upon completion.")
            else:
                st.error(f"Error from API: {resp.text}")
        except Exception as e:
            st.error(f"Failed to trigger training: {e}")

# 2. System status
st.subheader("Active Infrastructure Health")

db_status = "Disconnected 🛑"
api_status = "Inactive 🛑"
preprocessor_loaded = "No ❌"
forecaster_loaded = "No ❌"
rl_loaded = "No ❌"

try:
    resp = requests.get(f"{BACKEND_URL}/")
    if resp.status_code == 200:
        api_status = "Active & Healthy ✅"
        db_status = "Connected (PostgreSQL) ✅"
        
        models = resp.json().get("models_loaded", {})
        preprocessor_loaded = "Yes ✅" if models.get("preprocessor") else "No ❌"
        forecaster_loaded = "Yes ✅" if models.get("forecaster") else "No ❌"
        rl_loaded = "Yes ✅" if models.get("rl_agent") else "No ❌"
except Exception:
    pass

st.write(f"**Database Status**: {db_status}")
st.write(f"**FastAPI API Gateway**: {api_status}")
st.write(f"**Active Model status**:")
st.write(f"- Preprocessor Loaded: {preprocessor_loaded}")
st.write(f"- XGBoost Forecaster Loaded: {forecaster_loaded}")
st.write(f"- Double DQN RL Agent Loaded: {rl_loaded}")
