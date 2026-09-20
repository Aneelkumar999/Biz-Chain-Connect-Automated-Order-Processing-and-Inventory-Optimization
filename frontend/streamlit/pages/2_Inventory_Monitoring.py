import os
import streamlit as st
import pandas as pd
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
</style>
"""

st.markdown(premium_style, unsafe_allow_html=True)

st.title("📦 Inventory Monitoring")

st.markdown("""
<div class="premium-card">
    <h3 style="color:#a78bfa; margin-top:0;">Stock Level Snapshot</h3>
    <p style="color: #94a3b8; margin-size:0.95rem; margin-bottom:0;">
        Real-time warehouse tracking, identifying potential stockouts and healthy inventory balances across all active product SKUs.
    </p>
</div>
""", unsafe_allow_html=True)

# Fetch real-time data from backend
total_sku = "10"
low_stock_alerts = "0"
stockouts_avoided = "0"
skus_df = pd.DataFrame()

with st.spinner("Fetching stock levels..."):
    try:
        resp = requests.get(f"{BACKEND_URL}/dashboard-data")
        if resp.status_code == 200:
            data = resp.json()
            total_sku = str(data.get("total_products", 10))
            low_stock_alerts = str(data.get("active_alerts", 0))
            stockouts_avoided = str(data.get("stockouts_avoided", 0))
            
            skus_list = data.get("skus", [])
            if skus_list:
                skus_df = pd.DataFrame(skus_list)
    except Exception as e:
        st.warning(f"Connection to backend failed. Showing cached/offline stats. Error: {e}")

# KPI Cards
c1, c2, c3 = st.columns(3)
c1.metric("Total SKU Count", total_sku)
c2.metric("Low Stock Alerts", low_stock_alerts, delta="-1" if int(low_stock_alerts) > 0 else "0", delta_color="inverse")
c3.metric("Stockouts Avoided (AI)", stockouts_avoided)

# Inventory Table
st.subheader("Current Stock Levels & Replenishment Status")
if not skus_df.empty:
    def style_status(val):
        color = 'red' if val == 'Low' else 'green'
        return f'color: {color}; font-weight: bold'
        
    styled_df = skus_df.style.applymap(style_status, subset=['Status'])
    st.dataframe(styled_df, use_container_width=True)
else:
    fallback_df = pd.DataFrame({
        'Product_ID': ['85123A', '22423', '85099B'],
        'Product_Name': ['WHITE HANGING HEART T-LIGHT HOLDER', 'REGENCY CAKESTAND 3 TIER', 'JUMBO BAG RED RETROSPOT'],
        'Stock_Level': [150, 15, 200],
        'Status': ['Healthy', 'Low', 'Healthy']
    })
    st.table(fallback_df)
