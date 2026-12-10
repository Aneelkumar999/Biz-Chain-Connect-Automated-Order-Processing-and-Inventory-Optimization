import sys
from pathlib import Path
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rl_inventory_env import InventoryEnv
from src.dqn_agent import DoubleDQNAgent

def evaluate_metrics(model_path="models/dqn_model.pt", episodes=15):
    env = InventoryEnv()
    state_dim = 4
    action_dim = env.action_space.n
    agent = DoubleDQNAgent(state_dim, action_dim, double_dqn=True)
    
    path = Path(model_path)
    if not path.exists():
        fallback_path = Path("models/double_dqn_model.pt")
        if fallback_path.exists():
            path = fallback_path

    if path.exists():
        print(f"Loading Double DQN model from {path}")
        agent.model.load_state_dict(torch.load(path, weights_only=True))
        agent.model.eval()
    else:
        print(f"Warning: {path} not found. Using untrained agent.")

    all_turnovers = []
    all_stockouts = [] # events per month
    all_holding_costs = [] # $K per month
    all_fill_rates = []

    print(f"\nEvaluating Double DQN policy over {episodes} episodes...")

    for ep in range(episodes):
        np.random.seed(3000 + ep)
        state, _ = env.reset()
        done = False
        
        # Episode stats
        total_sales = 0
        total_inventory = 0
        stockout_days = 0 
        total_holding_cost = 0
        steps = 0

        while not done:
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(agent.device)
            with torch.no_grad():
                q_vals = agent.model(state_tensor)
                action = int(torch.argmax(q_vals).item())

            next_state, reward, done, _, info = env.step(action)
            
            sales = info['sales']
            demand = info['demand']
            holding = info['holding_cost']
            inv = info['inventory']
            
            total_sales += sales
            total_inventory += inv
            total_holding_cost += holding
            
            # Stockout definition: Demand > Sales (or Inventory == 0 and Demand > 0)
            if demand > sales:
                stockout_days += 1
            
            state = next_state
            steps += 1

        # Metrics for this episode (90 days = 3 months)
        avg_inv = total_inventory / steps if steps > 0 else 1
        turnover = total_sales / avg_inv if avg_inv > 0 else 0
        stockouts_per_month = stockout_days / 3.0
        holding_cost_per_month = (total_holding_cost / 3.0) / 1000.0
        fill_rate = 1.0 - (stockout_days / steps if steps > 0 else 0)
        
        all_turnovers.append(turnover)
        all_stockouts.append(stockouts_per_month)
        all_holding_costs.append(holding_cost_per_month)
        all_fill_rates.append(fill_rate)

    avg_turnover = float(np.mean(all_turnovers))
    avg_stockout = float(np.mean(all_stockouts))
    avg_holding = float(np.mean(all_holding_costs))
    avg_fill = float(np.mean(all_fill_rates))

    print("\n===== Double DQN Policy Evaluation Results (Monthly Average) =====")
    print(f"Inventory Turnover      : {avg_turnover:.2f} (Target: > 9.51) -> {'[PASSED]' if avg_turnover > 9.51 else '[FAIL]'}")
    print(f"Stockouts (per month)   : {avg_stockout:.2f} (Target: < 3.02) -> {'[PASSED]' if avg_stockout < 3.02 else '[FAIL]'}")
    print(f"Holding Cost ($K/month) : ${avg_holding:.2f}K (Target: < 14.32) -> {'[PASSED]' if avg_holding < 14.32 else '[FAIL]'}")
    print(f"Order Fill Rate         : {avg_fill*100:.1f}%")
    print("==================================================================\n")
    
    out_file = Path("extra_tools_and_reports/metrics_utf8.txt")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(f"Inventory Turnover: {avg_turnover:.2f}\n")
        f.write(f"Stockouts: {avg_stockout:.2f}\n")
        f.write(f"Holding Cost: {avg_holding:.2f}\n")
        f.write(f"Fill Rate: {avg_fill*100:.1f}%\n")
    
    return avg_turnover, avg_stockout, avg_holding

if __name__ == "__main__":
    evaluate_metrics()
