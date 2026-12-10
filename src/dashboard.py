import streamlit as st
import pandas as pd
import requests
from pathlib import Path

# ---------------- Config ----------------
API_URL = "http://127.0.0.1:8001"
DATA_DIR = Path("data")
FEATURE_FILE = DATA_DIR / "features" / "Time series features_ml.csv"

st.set_page_config(
    page_title="BizChainConnect — Autonomous Inventory Reorder",
    layout="wide"
)

st.title("📦 Autonomous Inventory Reorder System")
st.caption("Deep Ensemble Forecasting + Double Deep Q-Network (Double DQN) Autonomous Replenishment")

# ---------------- Load SKUs ----------------
@st.cache_data
def load_skus():
    try:
        df = pd.read_csv(FEATURE_FILE)
        return sorted(df["sku"].unique().tolist())
    except:
        return []

skus = load_skus()

# ---------------- Sidebar Engine Selection ----------------
st.sidebar.markdown("### 🧠 Replenishment Engine")
policy_choice = st.sidebar.radio(
    "Active Policy",
    [
        "Option C: Lead-Time Double DQN (8D + Live PO Pipeline)",
        "Option B: Double Deep Q-Network (4D Baseline)",
        "Option A: Rule-Based ROP (Heuristic Fallback)",
    ],
    index=0
)
if "Option C" in policy_choice:
    active_policy = "DDQN_LEADTIME"
elif "Option B" in policy_choice:
    active_policy = "Double DQN"
else:
    active_policy = "RULE"

st.sidebar.markdown("---")
# ---------------- Navigation ----------------
page = st.sidebar.radio("Navigate", ["Actionable Insights", "Product Predictions", "Global Overview", "Custom Predictions"])

# ---------------- Simulation State ----------------
if 'simulated_inventory' not in st.session_state:
    st.session_state['simulated_inventory'] = {}

def get_data_with_simulation(policy: str = "DQN"):
    """Fetches summary data and overrides with simulated inventory if present."""
    try:
        summary_resp = requests.get(f"{API_URL}/dashboard/summary?policy={policy}", timeout=10)
        if summary_resp.status_code == 200:
            data = summary_resp.json()
            df = pd.DataFrame(data)
            
            # Apply Simulation overrides
            for index, row in df.iterrows():
                sku = row['sku']
                if sku in st.session_state['simulated_inventory']:
                    sim_val = st.session_state['simulated_inventory'][sku]
                    df.at[index, 'available_inventory'] = int(sim_val)
                    
                    reorder_point = row['reorder_point']
                    forecast = row['forecasted_demand']
                    
                    if forecast > 0:
                        df.at[index, 'days_of_supply'] = round(sim_val / forecast, 1)
                    else:
                        df.at[index, 'days_of_supply'] = 999.0

                    if sim_val <= reorder_point:
                        df.at[index, 'action'] = "REORDER"
                        df.at[index, 'stock_status'] = "LOW"
                        target_stock = reorder_point + (forecast * 30)
                        df.at[index, 'suggested_order_qty'] = int(max(1, target_stock - sim_val))
                        df.at[index, 'recommendation_reason'] = f"{policy} Agent: Inventory below Reorder Point (Simulated)"
                    else:
                        df.at[index, 'action'] = "OK"
                        df.at[index, 'stock_status'] = "OK"
                        df.at[index, 'suggested_order_qty'] = 0
                        df.at[index, 'recommendation_reason'] = f"{policy} Agent: Healthy Stock Level (Simulated)"
                        
            return df
        else:
            st.error("Failed to load data from API. Make sure FastAPI server is running on port 8001.")
            return pd.DataFrame()
    except Exception as e:
        st.error(f"API Connection Error: {e}")
        return pd.DataFrame()

# ==========================================
# PAGE 1: ACTIONABLE INSIGHTS
# ==========================================
if page == "Actionable Insights":
    st.subheader("🚀 Actionable Insights & Autonomous Reorders")
    
    badge_color = "green" if "Option B" in policy_choice else "orange"
    st.markdown(
        f"**Active Decision Layer:** :{badge_color}[**{policy_choice}**] "
        f"| Backend: `{API_URL}`"
    )

    if st.button("Refresh Recommendations"):
        st.cache_data.clear()

    df = get_data_with_simulation(policy=active_policy)
    
    if not df.empty:
        # Filter for reorders
        reorder_df = df[df["action"] == "REORDER"].copy()
        
        # KPI Cards
        c1, c2, c3 = st.columns(3)
        c1.metric("Critical Reorders Needed", len(reorder_df), delta_color="inverse")
        if not reorder_df.empty:
            total_qty_needed = reorder_df["suggested_order_qty"].sum()
            c2.metric("Total Units to Order", f"{int(total_qty_needed):,}")
        else:
            c2.metric("Total Units to Order", "0")
        c3.metric("Decision Engine", active_policy)
        
        # Priority Table
        st.divider()
        if not reorder_df.empty:
            st.info(f"The following SKUs have been triggered for replenishment by the **{active_policy}** optimization engine.")
            
            display_cols = [
                "sku", "available_inventory", "forecasted_demand", 
                "days_of_supply", "reorder_point", "suggested_order_qty", "recommendation_reason"
            ]
            if "dqn_action" in reorder_df.columns and "Option B" in policy_choice:
                display_cols.insert(6, "dqn_action")

            st.dataframe(
                reorder_df[display_cols].sort_values("days_of_supply", ascending=True),
                column_config={
                    "days_of_supply": st.column_config.NumberColumn("Days Supply", format="%.1f days"),
                    "suggested_order_qty": st.column_config.NumberColumn("Suggested Qty (Units)"),
                    "dqn_action": st.column_config.NumberColumn("Double DQN Action (0-5)"),
                },
                width='stretch',
                height=500
            )
        else:
            st.success("🎉 No immediate reorders needed! Inventory levels are healthy.")

# ==========================================
# PAGE 2: PRODUCT PREDICTIONS
# ==========================================
elif page == "Product Predictions":
    st.subheader("🔎 Single Product Deep Dive & RL Policy Inference")
    st.markdown(f"**Evaluation Engine:** `Option {active_policy}`")
    
    if not skus:
        st.error("No SKUs found. Check data source.")
    else:
        # ---------------- UI Inputs (Side-by-Side) ----------------
        c_input1, c_input2 = st.columns(2)
        
        with c_input1:
            sku = st.selectbox("Select SKU", skus)

        # ---------------- Inventory Lookup ----------------
        current_inv_default = 0
        inventory_data = {}

        try:
            r = requests.get(f"{API_URL}/inventory/{sku}?policy={active_policy}", timeout=5)
            if r.status_code == 200:
                inventory_data = r.json()
                current_inv_default = inventory_data.get("available_inventory", 0)
        except Exception:
            pass
        
        if sku in st.session_state['simulated_inventory']:
            current_inv_val = st.session_state['simulated_inventory'][sku]
        else:
            current_inv_val = current_inv_default

        with c_input2:
            def update_inventory():
                st.session_state['simulated_inventory'][sku] = st.session_state[f"inv_input_{sku}"]

            current_inventory = st.number_input(
                "Current Inventory Level (Simulation)",
                min_value=0,
                value=int(current_inv_val),
                key=f"inv_input_{sku}",
                on_change=update_inventory
            )
            st.session_state['simulated_inventory'][sku] = current_inventory

        # ---------------- Inventory Status ----------------
        st.divider()
        st.subheader("📊 Inventory Status & Reorder Decision")

        if inventory_data:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric(f"Available Inventory", f"{inventory_data['available_inventory']} units")
            c2.metric("On Hand", inventory_data["on_hand"])
            c3.metric("Reserved", inventory_data["reserved"])
            c4.metric("Policy Used", inventory_data.get("policy", active_policy))

            if inventory_data["status"] == "OUT_OF_STOCK":
                st.error("❌ Out of Stock")
            elif inventory_data["status"] == "LOW":
                st.warning("⚠️ Low Inventory")
            else:
                st.success("✅ Inventory Healthy")

            st.caption(f"Snapshot date: {inventory_data['snapshot_date']} | Last updated: {inventory_data['last_updated']}")
        else:
            st.error("Inventory data not found or API error")

        # ---------------- Reorder Logic ----------------
        st.divider()
        st.subheader("📦 AI Autonomous Decision Breakdown")

        try:
            reorder_resp = requests.get(f"{API_URL}/reorder/{sku}?policy={active_policy}", timeout=5)
            if reorder_resp.status_code == 200:
                rdata = reorder_resp.json()
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Forecasted Daily Demand", rdata.get("forecasted_demand", 0.0))
                c2.metric("Reorder Point", rdata.get("reorder_point", 0.0))
                c3.metric("Lead Time", f"{rdata.get('lead_time_days', 7)} days")
                c4.metric("Suggested Order Qty", f"{rdata.get('suggested_order_qty', 0)} units")

                st.info(f"**Policy Reason:** {rdata.get('recommendation_reason')}")

                if active_policy == "DDQN_LEADTIME":
                    st.markdown("#### 🚚 In-Transit Pipeline & Inventory Position")
                    p1, p2, p3, p4, p5 = st.columns(5)
                    p1.metric("Inventory Position", f"{rdata.get('inventory_position', 0)} u")
                    p2.metric("Outstanding POs", f"{rdata.get('outstanding_order_qty', 0)} u")
                    p3.metric("Due 1–7d", f"{rdata.get('in_transit_1_7', 0)} u")
                    p4.metric("Due 8–14d", f"{rdata.get('in_transit_8_14', 0)} u")
                    p5.metric("Due 15+d", f"{rdata.get('in_transit_15_plus', 0)} u")

                if ("Option B" in policy_choice or "Option C" in policy_choice) and rdata.get("q_values"):
                    with st.expander("🧠 Double Deep Q-Network Internal Q-Values (Actions 0 - 5)"):
                        q_df = pd.DataFrame({
                            "Action": [f"Action {i} ({i*10} units)" for i in range(len(rdata["q_values"]))],
                            "Q-Value": rdata["q_values"]
                        })
                        st.table(q_df)

                st.divider()
                st.subheader("🧾 Simulated Purchase Orders")
                try:
                    with st.spinner("Loading purchase orders..."):
                        po_resp = requests.get(f"{API_URL}/purchase-orders?sku={sku}", timeout=5)
                    if po_resp.status_code == 200:
                        po_list = po_resp.json()
                        if po_list:
                            po_df = pd.DataFrame(po_list)[["order_id", "sku", "qty", "lead_time_days", "status", "created_at", "expected_delivery_at", "received_at"]]
                            st.dataframe(po_df, width='stretch')
                        else:
                            st.info("No purchase orders recorded for this SKU yet.")
                    else:
                        st.error(f"Could not load purchase orders (HTTP {po_resp.status_code}).")
                except Exception as po_err:
                    st.error(f"Purchase order API error: {po_err}")
            else:
                st.warning("Reorder details not available.")
        except Exception as e:
            st.error(f"Reorder API error: {e}")

# ==========================================
# PAGE 3: GLOBAL OVERVIEW
# ==========================================
elif page == "Global Overview":
    st.subheader("🌍 Global Inventory Overview")
    st.caption(f"Evaluated with **{policy_choice}**")
    
    if st.button("Refresh Data"):
        st.cache_data.clear()

    df_summary = get_data_with_simulation(policy=active_policy)

    if not df_summary.empty:
        total_skus = len(df_summary)
        reorder_needed = df_summary[df_summary["action"] == "REORDER"].shape[0]
        
        c1, c2, c3 = st.columns(3)
        c1.metric("Total SKUs", total_skus)
        c2.metric("Reorder Alerts", reorder_needed, delta_color="inverse")
        c3.metric("Autonomous Policy", active_policy)

        # Search Bar
        st.divider()
        search_query = st.text_input("🔍 Search by SKU", "").strip().upper()

        if search_query:
            df_summary = df_summary[df_summary["sku"].str.contains(search_query, na=False)]

        # Table
        st.dataframe(
            df_summary.style.map(
                lambda x: "color: red; font-weight: bold" if x == "REORDER" else "color: green", 
                subset=["action"]
            ),
            width='stretch',
            height=500
        )
        
        # Graph
        if not df_summary.empty:
            st.subheader("Inventory vs Reorder Point")
            chart_data = df_summary[["sku", "available_inventory", "reorder_point"]].set_index("sku")
            st.bar_chart(chart_data)

# ==========================================
# PAGE 4: CUSTOM PREDICTIONS
# ==========================================
elif page == "Custom Predictions":
    st.subheader("📂 Custom Data Predictions")
    st.markdown("Upload a CSV containing SKU features to generate dynamic demand forecasts and autonomous reorder decisions.")

    uploaded_file = st.file_uploader("Upload Features CSV", type=["csv"])
    
    if uploaded_file is not None:
        try:
            df_custom = pd.read_csv(uploaded_file)
            st.success("File uploaded successfully!")
            
            with st.expander("Preview Data"):
                st.dataframe(df_custom.head())
                
            if st.button("Run Predictions"):
                with st.spinner("Generating insights..."):
                    df_to_process = df_custom
                    if len(df_to_process) > 50000:
                        st.warning(f"⚠️ Truncating to first 50,000 rows for memory limits.")
                        df_to_process = df_to_process.head(50000)
                        
                    payload = df_to_process.to_dict(orient="records")
                    
                    try:
                        resp = requests.post(
                            f"{API_URL}/dashboard/custom_summary?policy={active_policy}",
                            json=payload,
                            timeout=90
                        )
                        if resp.status_code == 200:
                            data = resp.json()
                            df_result = pd.DataFrame(data)
                            
                            if not df_result.empty:
                                total_skus = len(df_result)
                                reorder_needed = df_result[df_result["action"] == "REORDER"].shape[0]
                                
                                c1, c2, c3 = st.columns(3)
                                c1.metric("Total SKUs Processed", total_skus)
                                c2.metric("Reorder Alerts", reorder_needed, delta_color="inverse")
                                c3.metric("Policy Used", active_policy)

                                st.divider()
                                st.subheader("Prediction Results")
                                st.dataframe(
                                    df_result.style.map(
                                        lambda x: "color: red; font-weight: bold" if x == "REORDER" else "color: green", 
                                        subset=["action"]
                                    ),
                                    width='stretch',
                                    height=400
                                )
                                
                                st.subheader("Inventory vs Reorder Point (Custom Data)")
                                chart_data = df_result[["sku", "available_inventory", "reorder_point"]].set_index("sku")
                                st.bar_chart(chart_data)
                            else:
                                st.warning("No valid predictions returned.")
                        else:
                            st.error(f"API Error: {resp.status_code} - {resp.text}")
                    except Exception as e:
                        st.error(f"Failed to communicate with API: {e}")
        except Exception as e:
            st.error(f"Error reading CSV: {e}")
