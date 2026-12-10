"""src/train_dqn_reorder.py
=============================================================================
BizChainConnect Phase 2 — Canonical 4D Double Deep Q-Network (DDQN) Training
=============================================================================
Preserves historical checkpoints (models/dqn_model.pt, models/double_dqn_model.pt)
and writes the reproducible canonical 4D baseline to:
  - models/ddqn_baseline_v2.pt
  - models/ddqn_baseline_v2.json
  - metrics/phase2_ddqn_training_log.csv
"""
from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.dqn_agent import DoubleDQNAgent
from src.rl_inventory_env import InventoryEnv

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
METRICS_DIR = BASE_DIR / "metrics"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_VERSION = "ddqn_baseline_v2"
STATE_FEATURES = ["inventory", "forecast", "demand_std", "sku_norm"]
ACTION_MAPPING = {str(i): int(i * 10) for i in range(6)}


def evaluate_policy(env: InventoryEnv, agent: DoubleDQNAgent, n_episodes: int = 15, base_seed: int = 3000) -> dict:
    """Evaluate greedy policy metrics over fixed benchmark seeds."""
    all_rewards, all_stockouts, all_turnovers, all_holding = [], [], [], []
    for ep in range(n_episodes):
        np.random.seed(base_seed + ep)
        state, _ = env.reset()
        done = False
        tot_sales = tot_inv = tot_hold = tot_rew = 0.0
        stockout_days = steps = 0
        while not done:
            action = agent.act(state, greedy=True)
            next_state, reward, done, _, info = env.step(action)
            tot_sales += info["sales"]
            tot_inv += info["inventory"]
            tot_hold += info["holding_cost"]
            tot_rew += reward
            if info["demand"] > info["sales"]:
                stockout_days += 1
            state = next_state
            steps += 1

        avg_inv = tot_inv / steps if steps else 1.0
        all_turnovers.append(tot_sales / avg_inv if avg_inv > 0 else 0.0)
        all_stockouts.append(stockout_days / 3.0)
        all_holding.append((tot_hold / 3.0) / 1000.0)
        all_rewards.append(tot_rew)

    return {
        "reward": float(np.mean(all_rewards)),
        "stockouts_per_month": float(np.mean(all_stockouts)),
        "turnover": float(np.mean(all_turnovers)),
        "holding_cost_k_per_month": float(np.mean(all_holding)),
    }


def main():
    print("=" * 70)
    print("BizChainConnect Phase 2: Canonical 4D Double DQN Baseline Training")
    print("=" * 70)

    env = InventoryEnv()
    state_dim = int(env.observation_space.shape[0])
    action_dim = int(env.action_space.n)

    hyperparams = {
        "lr": 0.0005,
        "gamma": 0.95,
        "batch_size": 64,
        "min_replay_size": 200,
        "tau": 0.005,
        "memory_maxlen": 20000,
        "epsilon_start": 1.0,
        "epsilon_decay": 0.985,
        "epsilon_min": 0.05,
        "loss_fn": "SmoothL1Loss",
        "optimizer": "Adam",
        "grad_clip_norm": 10.0,
        "episode_horizon_days": 90,
    }

    agent = DoubleDQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        double_dqn=True,
        lr=hyperparams["lr"],
        gamma=hyperparams["gamma"],
        batch_size=hyperparams["batch_size"],
        min_replay_size=hyperparams["min_replay_size"],
        tau=hyperparams["tau"],
        memory_maxlen=hyperparams["memory_maxlen"],
    )

    episodes = 120
    best_score = -float("inf")
    best_state_dict = None
    best_metrics = None
    best_episode = None
    training_log: list[dict] = []

    print(f"State Dimension  : {state_dim} {STATE_FEATURES}")
    print(f"Action Dimension : {action_dim} {ACTION_MAPPING}")
    print(f"Algorithm        : Double Deep Q-Network (van Hasselt et al., 2015)")
    print(f"Episodes         : {episodes}, Seed: {SEED}")
    print("-" * 70)

    for ep in range(1, episodes + 1):
        np.random.seed(SEED + ep)
        state, _ = env.reset()
        done = False
        cum_reward = 0.0
        stockout_count = 0
        unmet_demand = 0.0
        inv_history: list[float] = []
        losses: list[float] = []
        steps = 0

        while not done:
            action = agent.act(state)
            next_state, reward, done, _, info = env.step(action)

            agent.remember(state, action, reward, next_state, done)
            loss = agent.replay()
            if loss is not None:
                losses.append(loss)

            unmet = max(0.0, float(info["demand"] - info["sales"]))
            if unmet > 0:
                stockout_count += 1
                unmet_demand += unmet
            inv_history.append(float(info["inventory"]))

            state = next_state
            cum_reward += float(reward)
            steps += 1

        avg_reward = cum_reward / steps if steps else 0.0
        avg_inv = float(np.mean(inv_history)) if inv_history else 0.0
        mean_td_loss = float(np.mean(losses)) if losses else 0.0

        training_log.append({
            "episode": ep,
            "cumulative_reward": round(cum_reward, 4),
            "average_reward": round(avg_reward, 4),
            "stockout_count": int(stockout_count),
            "unmet_demand": round(unmet_demand, 2),
            "avg_inventory": round(avg_inv, 4),
            "td_loss": round(mean_td_loss, 6),
            "epsilon": round(float(agent.epsilon), 6),
        })

        agent.epsilon = max(agent.epsilon_min, agent.epsilon * agent.epsilon_decay)

        if ep >= 20 and ep % 10 == 0:
            metrics = evaluate_policy(env, agent, n_episodes=15)
            score = metrics["reward"] - metrics["stockouts_per_month"] * 100.0
            print(
                f"Episode {ep:3d}/{episodes} | "
                f"Eval Reward: {metrics['reward']:8.2f} | "
                f"Stockouts: {metrics['stockouts_per_month']:4.2f}/mo | "
                f"Turnover: {metrics['turnover']:5.2f} | "
                f"Holding: ${metrics['holding_cost_k_per_month']:.3f}K | "
                f"TD Loss: {mean_td_loss:7.3f} | "
                f"Epsilon: {agent.epsilon:.3f}",
                flush=True,
            )
            if score > best_score:
                best_score = score
                best_metrics = metrics
                best_episode = ep
                best_state_dict = {k: v.cpu().clone() for k, v in agent.model.state_dict().items()}

    if best_state_dict is None:
        best_state_dict = {k: v.cpu().clone() for k, v in agent.model.state_dict().items()}
        best_metrics = evaluate_policy(env, agent, n_episodes=15)
        best_episode = episodes

    ckpt_path = MODEL_DIR / f"{MODEL_VERSION}.pt"
    meta_path = MODEL_DIR / f"{MODEL_VERSION}.json"
    log_path = METRICS_DIR / "phase2_ddqn_training_log.csv"

    torch.save(best_state_dict, ckpt_path)
    pd.DataFrame(training_log).to_csv(log_path, index=False)

    metadata = {
        "model_version": MODEL_VERSION,
        "checkpoint_file": f"models/{MODEL_VERSION}.pt",
        "training_log_file": "metrics/phase2_ddqn_training_log.csv",
        "algorithm": "Double Deep Q-Network (Double DQN)",
        "architecture": "MLP(4 -> 128 -> ReLU -> 128 -> ReLU -> 6)",
        "state_dimension": state_dim,
        "state_feature_names": STATE_FEATURES,
        "state_feature_order": {name: idx for idx, name in enumerate(STATE_FEATURES)},
        "action_dimension": action_dim,
        "action_mapping": ACTION_MAPPING,
        "normalization_method": "inventory clamped to [0, 200]; sku_norm = sku_id / max_sku_id in [0, 1]",
        "training_episodes": episodes,
        "best_checkpoint_episode": best_episode,
        "hyperparameters": hyperparams,
        "random_seeds": {"python": SEED, "numpy": SEED, "torch": SEED, "eval_base_seed": 3000},
        "training_date": datetime.now(timezone.utc).isoformat(),
        "environment_version": "InventoryEnv-v1 (4D state, 0-day lead time baseline)",
        "forecast_model_version": "xgb_model_v2 (2.0.0)",
        "evaluation_metrics": best_metrics,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("=" * 70)
    print(f"Saved checkpoint : {ckpt_path}")
    print(f"Saved metadata   : {meta_path}")
    print(f"Saved train log  : {log_path}")
    print(f"Best eval metrics (ep {best_episode}): {best_metrics}")
    print("=" * 70)


if __name__ == "__main__":
    main()
