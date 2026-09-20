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

st.title("🤖 RL Inventory Optimization")

st.markdown("""
<div class="premium-card">
    <h3 style="color:#10b981; margin-top:0;">Double Deep Q-Network Agent Recommendation</h3>
    <p style="color: #94a3b8; margin-size:0.95rem; margin-bottom:0;">
        Request optimal ordering quantities computed by the Double DQN network, striking a perfect mathematical balance between holding costs, ordering costs, and stockout penalties.
    </p>
</div>
""", unsafe_allow_html=True)

# Get available products from backend
product_ids = []
try:
    resp = requests.get(f"{BACKEND_URL}/dashboard-data")
    if resp.status_code == 200:
        skus = resp.json().get("skus", [])
        product_ids = [s["Product_ID"] for s in skus]
except Exception:
    pass

if not product_ids:
    product_ids = ["85123A", "22423", "85099B"]

selected_pid = st.selectbox("Select Product to Optimize", product_ids)

# Fetch dynamic product details from backend
dyn_inv = 15
dyn_dem = 50.0
dyn_lead = 2
prod_name = ""

try:
    p_resp = requests.get(f"{BACKEND_URL}/product-details/{selected_pid}")
    if p_resp.status_code == 200:
        p_data = p_resp.json()
        dyn_inv = int(p_data.get("current_inventory", 15))
        dyn_dem = float(p_data.get("forecasted_demand", 50.0))
        dyn_lead = int(p_data.get("lead_time", 2))
        prod_name = p_data.get("product_name", "")
except Exception:
    pass

if prod_name:
    st.info(f"📦 **Selected Item**: {prod_name} (`{selected_pid}`)")

max_val_inv = max(100000, dyn_inv * 2)
max_val_dem = max(1000000.0, float(dyn_dem) * 2.0)

st.markdown("### Agent State Inputs")
col1, col2, col3 = st.columns(3)
with col1:
    current_inv = st.number_input("Current Warehouse Stock", min_value=0, max_value=max_val_inv, value=dyn_inv, key=f"inv_{selected_pid}")
with col2:
    forecasted_dem = st.number_input("XGBoost Forecasted Demand", min_value=0.0, max_value=max_val_dem, value=dyn_dem, key=f"dem_{selected_pid}")
with col3:
    lead_time = st.number_input("Lead Time (Days)", min_value=1, max_value=30, value=dyn_lead, key=f"lead_{selected_pid}")

if st.button("Run DQN Agent Decision"):
    with st.spinner("Interrogating RL Agent network..."):
        try:
            payload = {
                "product_id": selected_pid,
                "current_inventory": int(current_inv),
                "forecasted_demand": float(forecasted_dem),
                "lead_time": int(lead_time)
            }
            resp = requests.post(f"{BACKEND_URL}/inventory-decision", json=payload)
            if resp.status_code == 200:
                result = resp.json()
                recommended_qty = result.get("recommended_order_quantity", 0)
                q_value = result.get("expected_reward", 0.0)
                
                st.markdown("---")
                st.subheader("Agent Recommendation")
                
                if recommended_qty > 0:
                    st.success(f"🤖 Recommended Reorder Quantity: **{recommended_qty} units**")
                else:
                    st.info("🤖 Recommended Reorder Quantity: **0 units** (Current stock is sufficient)")
                    
                st.metric(label="Expected Action Q-Value (Reward)", value=f"{q_value:.2f}")
                st.caption("Note: The reinforcement learning agent acts to minimize the sum of ordering costs, holding costs, and stockout penalties over time. A higher Q-value represents a more optimal state-action value.")
            else:
                st.error(f"Error from API: {resp.text}")
        except Exception as e:
            st.error(f"Failed to connect to backend: {e}")
