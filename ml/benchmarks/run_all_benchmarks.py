import os
import json
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch

from ml.preprocessing.pipeline import DataPreprocessor
from ml.xgboost.train import DemandForecaster
from ml.rl.agent import DoubleDQNAgent
from ml.rl.environment import InventoryEnv
from ml.benchmarks.forecasting_baselines import ForecastingBenchmark
from ml.benchmarks.optimization_baselines import StandardDQNAgent, ClassicalsSPolicy, ClassicalEOQPolicy

# Output directory for paper figures
PLOTS_DIR = 'plots'
os.makedirs(PLOTS_DIR, exist_ok=True)

def load_data():
    data_path = 'datasets/archive/data.csv'
    df = pd.read_csv(data_path, encoding='ISO-8859-1')
    mapping = {
        'StockCode': 'Product_ID',
        'Quantity': 'Units_Sold',
        'InvoiceDate': 'Order_Date',
        'Description': 'Product_Name',
        'Country': 'Region',
        'CustomerID': 'Customer_Type'
    }
    df = df.rename(columns=mapping)
    df['Order_Date'] = pd.to_datetime(df['Order_Date'])
    df['Units_Sold'] = df['Units_Sold'].astype(float)
    df = df[df['Units_Sold'] > 0]
    df['Category'] = 'General'
    df['Customer_Type'] = df['Customer_Type'].fillna('Unknown').astype(str)
    
    top_products = df.groupby('Product_ID')['Units_Sold'].sum().nlargest(20).index
    df_subset = df[df['Product_ID'].isin(top_products)].reset_index(drop=True)
    return df_subset

def run_forecasting_benchmarks(df_subset):
    print("\n" + "="*50)
    print("1. RUNNING FORECASTING BENCHMARKS")
    print("="*50)
    
    preprocessor = DataPreprocessor()
    df_preprocessed = preprocessor.fit_transform(df_subset)
    
    forecaster = DemandForecaster()
    X, y = forecaster.prepare_data(df_preprocessed)
    
    # Train-test split (80-20 temporal)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    benchmark = ForecastingBenchmark()
    df_results = benchmark.evaluate_all(X_train, y_train, X_test, y_test)
    
    print("\n--- FORECASTING METRICS BENCHMARK TABLE ---")
    print(df_results.to_string())
    
    # Save Bar Plot
    plt.figure(figsize=(9, 5))
    sns.set_theme(style="whitegrid")
    ax = df_results[['RMSE', 'MAE']].plot(kind='bar', figsize=(9, 5), colormap='viridis')
    plt.title('Forecasting Baseline Metric Comparison (Lower is Better)', fontsize=14, fontweight='bold')
    plt.ylabel('Error Units')
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'forecasting_comparison.png'), dpi=300)
    plt.close()
    
    xgb_model = benchmark.models['XGBoost (Proposed)']
    return df_preprocessed, xgb_model, X, y, df_results

def run_optimization_benchmarks(df_preprocessed, xgb_model, X, y):
    print("\n" + "="*50)
    print("2. RUNNING MULTI-SEED RL OPTIMIZATION BENCHMARKS")
    print("="*50)
    
    df_rl = df_preprocessed.copy()
    df_rl['Forecasted_Demand'] = xgb_model.predict(X)
    df_rl['Actual_Demand'] = y.values
    df_rl['Historical_Sales'] = df_rl['Units_Sold']
    
    # Subsample data to 300 steps per episode for fast execution
    df_rl = df_rl.head(300).reset_index(drop=True)
    
    env_config = {
        'initial_inventory': 100,
        'lead_time': 2,
        'holding_cost': 0.1,
        'stockout_cost': 10.0,
        'ordering_cost': 5.0
    }
    
    seeds = [42, 101, 2024, 777, 999]
    episodes = 25
    
    ddqn_seed_rewards = []
    sdqn_seed_rewards = []
    
    for seed in seeds:
        print(f"Training across Random Seed {seed}...")
        # Double DQN
        env = InventoryEnv(df_rl, env_config)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        agent_ddqn = DoubleDQNAgent(state_dim=env.n_states, action_dim=len(env.action_space))
        rewards_ddqn = []
        for ep in range(episodes):
            state = env.reset()
            total_r = 0
            done = False
            while not done:
                action = agent_ddqn.select_action(state)
                next_state, reward, done, _ = env.step(action)
                agent_ddqn.memory.append((state, action, reward, next_state, done))
                agent_ddqn.update()
                state = next_state
                total_r += reward
            if ep % 5 == 0:
                agent_ddqn.update_target()
            rewards_ddqn.append(total_r)
        ddqn_seed_rewards.append(rewards_ddqn)
        
        # Standard DQN
        env_sdqn = InventoryEnv(df_rl, env_config)
        agent_sdqn = StandardDQNAgent(state_dim=env_sdqn.n_states, action_dim=len(env_sdqn.action_space), seed=seed)
        rewards_sdqn = []
        for ep in range(episodes):
            state = env_sdqn.reset()
            total_r = 0
            done = False
            while not done:
                action = agent_sdqn.select_action(state)
                next_state, reward, done, _ = env_sdqn.step(action)
                agent_sdqn.memory.append((state, action, reward, next_state, done))
                agent_sdqn.update()
                state = next_state
                total_r += reward
            rewards_sdqn.append(total_r)
        sdqn_seed_rewards.append(rewards_sdqn)

    # Plot Multi-seed Convergence Curve with Shaded Standard Deviation Band
    ddqn_arr = np.array(ddqn_seed_rewards) # (seeds, episodes)
    sdqn_arr = np.array(sdqn_seed_rewards)
    
    ddqn_mean, ddqn_std = np.mean(ddqn_arr, axis=0), np.std(ddqn_arr, axis=0)
    sdqn_mean, sdqn_std = np.mean(sdqn_arr, axis=0), np.std(sdqn_arr, axis=0)
    
    ep_axis = np.arange(1, episodes + 1)
    
    plt.figure(figsize=(9, 5))
    plt.plot(ep_axis, ddqn_mean, label='Double DQN (Proposed)', color='#10b981', linewidth=2.5)
    plt.fill_between(ep_axis, ddqn_mean - ddqn_std, ddqn_mean + ddqn_std, color='#10b981', alpha=0.2)
    
    plt.plot(ep_axis, sdqn_mean, label='Standard DQN', color='#ef4444', linewidth=2.0, linestyle='--')
    plt.fill_between(ep_axis, sdqn_mean - sdqn_std, sdqn_mean + sdqn_std, color='#ef4444', alpha=0.15)
    
    plt.title('Multi-Seed Training Convergence (Mean ± 1 std dev over 5 Seeds)', fontsize=13, fontweight='bold')
    plt.xlabel('Episodes')
    plt.ylabel('Cumulative Reward (Higher is Better)')
    plt.legend(loc='lower right')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'rl_convergence_5seeds.png'), dpi=300)
    plt.close()
    
    # 3. Evaluate Operational Baselines
    print("\n--- INVENTORY REPLENISHMENT POLICY BENCHMARK TABLE ---")
    # Evaluate Classical Policies
    policy_sS = ClassicalsSPolicy()
    policy_eoq = ClassicalEOQPolicy(mean_demand=np.mean(df_rl['Actual_Demand']))
    
    env_eval = InventoryEnv(df_rl, env_config)
    
    def eval_policy(policy_type, agent=None):
        state = env_eval.reset()
        done = False
        tot_cost = 0
        tot_holding = 0
        tot_stockout = 0
        orders_placed = 0
        
        step_count = 0
        while not done:
            if policy_type == 'Double DQN':
                agent.epsilon = 0.0
                action_idx = agent.select_action(state)
            elif policy_type == 'Standard DQN':
                agent.epsilon = 0.0
                action_idx = agent.select_action(state)
            elif policy_type == '(s, S) Policy':
                action_idx = policy_sS.get_order_quantity(state[0])
            elif policy_type == 'EOQ + Safety Stock':
                action_idx = policy_eoq.get_order_quantity(state[0])
                
            qty = env_eval.action_space[action_idx]
            if qty > 0:
                orders_placed += 1
                
            next_state, reward, done, info = env_eval.step(action_idx)
            tot_cost += -reward
            state = next_state
            step_count += 1
            
        return {
            'Total Cost ($)': float(round(tot_cost, 2)),
            'Avg Cost/Day ($)': float(round(tot_cost / max(1, step_count), 2)),
            'Orders Placed': orders_placed
        }

    opt_results = {
        'Double DQN (Proposed)': eval_policy('Double DQN', agent_ddqn),
        'Standard DQN': eval_policy('Standard DQN', agent_sdqn),
        'Classical (s, S) Policy': eval_policy('(s, S) Policy'),
        'EOQ + Safety Stock': eval_policy('EOQ + Safety Stock')
    }
    
    df_opt = pd.DataFrame(opt_results).T
    print(df_opt.to_string())
    
    # Pareto Plot Total Cost vs Orders Placed
    plt.figure(figsize=(8, 5))
    for idx, row in df_opt.iterrows():
        color = '#10b981' if 'Double DQN' in idx else '#3b82f6'
        plt.scatter(row['Orders Placed'], row['Total Cost ($)'], s=150, label=idx, color=color)
        plt.annotate(idx, (row['Orders Placed'] + 1, row['Total Cost ($)'] + 50), fontsize=9)
        
    plt.title('Cost vs Replenishment Frequency Pareto Trade-off', fontsize=13, fontweight='bold')
    plt.xlabel('Number of Orders Placed')
    plt.ylabel('Total Operating Cost ($)')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'cost_reduction_pareto.png'), dpi=300)
    plt.close()
    
    return df_opt

def main():
    df_subset = load_data()
    df_prep, forecaster, X, y, df_forecast_results = run_forecasting_benchmarks(df_subset)
    df_opt_results = run_optimization_benchmarks(df_prep, forecaster, X, y)
    
    print("\n" + "="*50)
    print("SUCCESS: ALL BENCHMARKS & PUBLICATION PLOTS GENERATED!")
    print(f"Figures saved in '{PLOTS_DIR}/':")
    print(f"- {PLOTS_DIR}/forecasting_comparison.png")
    print(f"- {PLOTS_DIR}/rl_convergence_5seeds.png")
    print(f"- {PLOTS_DIR}/cost_reduction_pareto.png")
    print("="*50)

if __name__ == "__main__":
    main()
