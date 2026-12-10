"""Paired-policy comparison on the Double DQN inventory env.

All policies face identical demand draws and initial conditions (np.random is
re-seeded before every episode) so the comparison is paired, not independent.
"""
import sys
from pathlib import Path
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rl_inventory_env import InventoryEnv
from src.dqn_agent import DoubleDQNAgent

N_EPISODES = 30
LEAD_TIME_DAYS = 15
MIN_SAFETY_STOCK = 50


def build_agent():
    env = InventoryEnv()
    agent = DoubleDQNAgent(4, env.action_space.n, double_dqn=True)
    p = Path("models/dqn_model.pt")
    if not p.exists():
        p = Path("models/double_dqn_model.pt")
    if p.exists():
        agent.model.load_state_dict(torch.load(p, weights_only=True))
        agent.model.eval()
    return agent


def run_policy(env, agent, policy, seed):
    np.random.seed(seed)
    state, _ = env.reset()
    done = False
    total_sales = total_inv = total_hold = 0
    stockout_days = 0
    steps = 0
    while not done:
        forecast = float(state[1])
        if policy in ("double_dqn", "dqn"):
            with torch.no_grad():
                action = int(torch.argmax(agent.model(torch.FloatTensor(state).unsqueeze(0))).item())
        elif policy == "random":
            action = int(np.random.randint(0, env.action_space.n))
        elif policy == "always_zero":
            action = 0
        elif policy == "always_max":
            action = env.action_space.n - 1
        elif policy == "order_up_to":
            target = forecast * LEAD_TIME_DAYS + max(MIN_SAFETY_STOCK, forecast * 7)
            need = max(0.0, target - float(state[0]))
            action = int(min(env.action_space.n - 1, np.ceil(need / 10.0)))
        else:
            raise ValueError(policy)

        state, reward, done, _, info = env.step(action)
        total_sales += info["sales"]
        total_inv += info["inventory"]
        total_hold += info["holding_cost"]
        if info["demand"] > info["sales"]:
            stockout_days += 1
        steps += 1

    avg_inv = total_inv / steps if steps else 1
    return {
        "turnover": total_sales / avg_inv if avg_inv > 0 else 0.0,
        "stockouts_pm": stockout_days / 3.0,
        "holding_k_pm": (total_hold / 3.0) / 1000.0,
        "fill_rate": 1 - (stockout_days / steps),
    }


def main():
    agent = build_agent()
    env = InventoryEnv()
    policies = ["double_dqn", "random", "always_zero", "always_max", "order_up_to"]
    results = {p: [] for p in policies}

    for ep in range(N_EPISODES):
        seed = 1000 + ep
        for p in policies:
            results[p].append(run_policy(env, agent, p, seed))

    print(f"\n===== PAIRED POLICY COMPARISON ({N_EPISODES} episodes, identical seeds) =====")
    hdr = f"{'policy':<14}{'turnover':>20}{'stockouts/mo':>20}{'holding $K/mo':>20}{'fill rate':>16}"
    print(hdr)
    print("-" * len(hdr))
    for p in policies:
        t = np.array([r["turnover"] for r in results[p]])
        s = np.array([r["stockouts_pm"] for r in results[p]])
        h = np.array([r["holding_k_pm"] for r in results[p]])
        f = np.array([r["fill_rate"] for r in results[p]])
        print(f"{p:<14}"
              f"{t.mean():>10.2f}+-{t.std():<8.2f}"
              f"{s.mean():>11.2f}+-{s.std():<7.2f}"
              f"{h.mean():>11.3f}+-{h.std():<7.3f}"
              f"{f.mean():>9.1%} +-{f.std():<4.1%}")
    print("=" * len(hdr))

    d = results["double_dqn"]
    for p in policies:
        if p == "double_dqn":
            continue
        b = results[p]
        diffs = [x["fill_rate"] - y["fill_rate"] for x, y in zip(d, b)]
        wins = sum(1 for x in diffs if x > 0)
        print(f"Double DQN vs {p:<12}: fill-rate win {wins}/{N_EPISODES}, "
              f"mean delta {np.mean(diffs):+.1%}")
    print()


if __name__ == "__main__":
    main()
