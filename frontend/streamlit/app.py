import streamlit as st

# Set premium page config
st.set_page_config(
    page_title="Biz Chain Connect | Intelligent Supply Chain",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling block (CSS injection)
premium_style = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');
    
    /* Font styles */
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    
    /* Main container background */
    .stApp {
        background: radial-gradient(circle at 10% 20%, rgba(18, 22, 33, 1) 0%, rgba(9, 10, 15, 1) 90%);
        color: #e2e8f0;
    }
    
    /* Glassmorphism sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: rgba(15, 23, 42, 0.6) !important;
        backdrop-filter: blur(12px) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Premium Cards for content */
    .premium-card {
        background: rgba(30, 41, 59, 0.45);
        backdrop-filter: blur(8px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
        transition: transform 0.3s ease, border-color 0.3s ease;
    }
    
    .premium-card:hover {
        transform: translateY(-4px);
        border-color: rgba(99, 102, 241, 0.4);
    }
    
    /* Gradient badge styling */
    .badge {
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
        color: white;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-block;
        margin-bottom: 10px;
    }
    
    /* Metric styling */
    div[data-testid="stMetricValue"] {
        font-family: 'Outfit', sans-serif;
        font-size: 2.2rem !important;
        font-weight: 700 !important;
        background: linear-gradient(to right, #60a5fa, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    /* Custom button styling */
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

# Main Dashboard Entry
st.title("⚡ Biz Chain Connect")

# Glassmorphism Card 1: Introduction
st.markdown("""
<div class="premium-card">
    <span class="badge">AI-Powered Optimization</span>
    <h2 style="margin-top:0;">Intelligent Supply Chain & Inventory Optimization</h2>
    <p style="color: #94a3b8; font-size:1.1rem; line-height:1.6;">
        Biz Chain Connect integrates <strong>state-of-the-art XGBoost Time-Series Forecasting</strong> with 
        a <strong>Double Deep Q-Network (Double DQN) Reinforcement Learning Agent</strong> to achieve autonomous, 
        cost-minimal, and high-resiliency warehouse reordering operations.
    </p>
</div>
""", unsafe_allow_html=True)

# Three column grid of features
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="premium-card" style="height:250px;">
        <h3 style="color:#60a5fa; margin-top:0;">📈 Demand Forecasting</h3>
        <p style="color: #94a3b8; font-size:0.95rem;">
            Predicts customer demand patterns using Cyclical Time Encoding, Lag Sales, and rolling multi-day average features on XGBoost Regressor.
        </p>
        <a href="/Demand_Forecasting" target="_self" style="color:#60a5fa; text-decoration:none; font-weight:600;">Go to module →</a>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="premium-card" style="height:250px;">
        <h3 style="color:#a78bfa; margin-top:0;">🤖 RL Optimization</h3>
        <p style="color: #94a3b8; font-size:0.95rem;">
            Autonomous ordering agent trained using a customized Double DQN environment to minimize warehouse holding costs, stockouts, and processing costs.
        </p>
        <a href="/RL_Optimization" target="_self" style="color:#a78bfa; text-decoration:none; font-weight:600;">Go to module →</a>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="premium-card" style="height:250px;">
        <h3 style="color:#34d399; margin-top:0;">📊 Sim & Analytics</h3>
        <p style="color: #94a3b8; font-size:0.95rem;">
            A real-world supply chain simulator to compare the performance, savings, and turnover rates of different policies side by side.
        </p>
        <a href="/Analytics" target="_self" style="color:#34d399; text-decoration:none; font-weight:600;">Go to module →</a>
    </div>
    """, unsafe_allow_html=True)

st.sidebar.success("Choose a module above to get started.")
