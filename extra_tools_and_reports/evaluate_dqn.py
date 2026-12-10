import sys
from pathlib import Path
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rl_inventory_env import InventoryEnv
from src.dqn_agent import DoubleDQNAgent

def evaluate():
    print("Starting Double DQN Policy Evaluation...")
    
    # Setup
    env = InventoryEnv()
    state_dim = 4
    action_dim = env.action_space.n
    agent = DoubleDQNAgent(state_dim, action_dim, double_dqn=True)
    
    # Load Model
    model_path = Path("models/dqn_model.pt")
    if not model_path.exists():
        model_path = Path("models/double_dqn_model.pt")
        
    if model_path.exists():
        print(f"Loading Double DQN model from {model_path}")
        agent.model.load_state_dict(torch.load(model_path, weights_only=True))
        agent.model.eval()
    else:
        print(f"Warning: {model_path} not found. Running with random weights.")

    # Evaluation Config
    num_episodes = 10
    total_rewards = []
    avg_inventories = []
    reorder_counts = []
    stockout_counts = []
    
    for ep in range(num_episodes):
        np.random.seed(4000 + ep)
        state, _ = env.reset()
        done = False
        ep_reward = 0
        ep_inventory = []
        ep_reorders = 0
        ep_stockouts = 0
        
        while not done:
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(agent.device)
            with torch.no_grad():
                q_vals = agent.model(state_tensor)
                action = int(torch.argmax(q_vals).item())
            
            next_state, reward, done, _, info = env.step(action)
            
            ep_reward += reward
            ep_inventory.append(info["inventory"])
            if action > 0:
                ep_reorders += 1
            if info["demand"] > info["sales"]:
                ep_stockouts += 1
                
            state = next_state
            
        total_rewards.append(ep_reward)
        avg_inventories.append(np.mean(ep_inventory))
        reorder_counts.append(ep_reorders)
        stockout_counts.append(ep_stockouts / 3.0)

    # Summary Stats
    mean_reward = np.mean(total_rewards)
    mean_inv = np.mean(avg_inventories)
    mean_reorders = np.mean(reorder_counts)
    mean_stockouts = np.mean(stockout_counts)
    
    print("\n===== Double DQN Policy Evaluation Results =====")
    print(f"Episodes Evaluated : {num_episodes}")
    print(f"Average Reward     : {mean_reward:.2f}")
    print(f"Average Inventory  : {mean_inv:.2f}")
    print(f"Avg Reorders/Ep    : {mean_reorders:.2f}")
    print(f"Stockouts/Month    : {mean_stockouts:.2f}")
    print("================================================\n")

if __name__ == "__main__":
    evaluate()
