"""src/train_ddqn_leadtime.py
=============================================================================
BizChainConnect Phase 3 — Lead-Time-Aware 8D Double DQN Training
=============================================================================
Trains a separate Lead-Time-Aware Double DQN agent strictly on training-period
historical demand replay (<= 2018-04-20), validates on (2018-04-28..2018-06-15),
and preserves models/ddqn_baseline_v2.pt untouched.

Outputs:
  - models/ddqn_leadtime_v1.pt
  - models/ddqn_leadtime_v1.json
  - metrics/phase3_ddqn_leadtime_training_log.csv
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
from src.rl_leadtime_env import LEADTIME_STATE_FEATURES, LeadTimeInventoryEnv, load_rl_config

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
METRICS_DIR = BASE_DIR / "metrics"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_VERSION = "ddqn_leadtime_v1"
ACTION_MAPPING = {str(i): int(i * 10) for i in range(6)}


def evaluate_leadtime_policy(
    env: LeadTimeInventoryEnv,
    agent: DoubleDQNAgent,
    n_episodes: int = 20,
    base_seed: int = 5000,
) -> dict:
    """Evaluate greedy 8D Double DQN policy over fixed validation episodes."""
    rewards, stockouts_pm, turnovers, holding_pm, fill_rates = [], [], [], [], []
    for ep in range(n_episodes):
        np.random.seed(base_seed + ep)
        state, _ = env.reset()
        done = False
        tot_sales = tot_demand = tot_inv = tot_hold = tot_rew = 0.0
        stockout_days = steps = 0
        while not done:
            action = agent.act(state, greedy=True)
            next_state, reward, done, _, info = env.step(action)
            tot_sales += info["sales"]
            tot_demand += info["demand"]
            tot_inv += info["on_hand"]
            tot_hold += info["holding_cost"]
            tot_rew += reward
            if info["unmet_demand"] > 0:
                stockout_days += 1
            state = next_state
            steps += 1

        months = max(1e-6, steps / 30.0)
        avg_inv = tot_inv / steps if steps else 1.0
        turnovers.append(tot_sales / avg_inv if avg_inv > 0 else 0.0)
        stockouts_pm.append(stockout_days / months)
        holding_pm.append((tot_hold / months) / 1000.0)
        fill_rates.append((tot_sales / tot_demand * 100.0) if tot_demand > 0 else 100.0)
        rewards.append(tot_rew)

    return {
        "reward": round(float(np.mean(rewards)), 4),
        "stockouts_per_month": round(float(np.mean(stockouts_pm)), 4),
        "turnover": round(float(np.mean(turnovers)), 4),
        "holding_cost_k_per_month": round(float(np.mean(holding_pm)), 4),
        "unit_fill_rate_pct": round(float(np.mean(fill_rates)), 2),
    }


def main():
    print("=" * 72)
    print("BizChainConnect Phase 3: Lead-Time-Aware 8D Double DQN Training")
    print("=" * 72)

    cfg = load_rl_config()
    train_env = LeadTimeInventoryEnv(mode="train", variable_lead_time=False)
    val_det_env = LeadTimeInventoryEnv(mode="val", variable_lead_time=False)
    val_var_env = LeadTimeInventoryEnv(mode="val", variable_lead_time=True)

    state_dim = int(train_env.observation_space.shape[0])
    action_dim = int(train_env.action_space.n)

    hyperparams = {
        "lr": 0.0005,
        "gamma": 0.95,
        "batch_size": 64,
        "min_replay_size": 300,
        "tau": 0.005,
        "memory_maxlen": 30000,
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

    episodes = 150
    best_score = -float("inf")
    best_state_dict = None
    best_val_metrics = None
    best_episode = None
    training_log: list[dict] = []

    print(f"State Dimension  : {state_dim} {LEADTIME_STATE_FEATURES}")
    print(f"Action Dimension : {action_dim} {ACTION_MAPPING}")
    print(f"Episodes         : {episodes} (Train <= 2018-04-20, Val 2018-04-28..2018-06-15)")
    print("-" * 72)

    for ep in range(1, episodes + 1):
        np.random.seed(SEED + ep)
        state, _ = train_env.reset()
        done = False
        cum_reward = 0.0
        stockout_count = 0
        unmet_demand = 0.0
        inv_hist: list[float] = []
        losses: list[float] = []
        steps = 0

        while not done:
            action = agent.act(state)
            next_state, reward, done, _, info = train_env.step(action)

            agent.remember(state, action, reward, next_state, done)
            loss = agent.replay()
            if loss is not None:
                losses.append(loss)

            if info["unmet_demand"] > 0:
                stockout_count += 1
                unmet_demand += float(info["unmet_demand"])
            inv_hist.append(float(info["on_hand"]))

            state = next_state
            cum_reward += float(reward)
            steps += 1

        training_log.append({
            "episode": ep,
            "cumulative_reward": round(cum_reward, 4),
            "average_reward": round(cum_reward / steps if steps else 0.0, 4),
            "stockout_count": int(stockout_count),
            "unmet_demand": round(unmet_demand, 2),
            "avg_inventory": round(float(np.mean(inv_hist)) if inv_hist else 0.0, 4),
            "td_loss": round(float(np.mean(losses)) if losses else 0.0, 6),
            "epsilon": round(float(agent.epsilon), 6),
        })

        agent.epsilon = max(agent.epsilon_min, agent.epsilon * agent.epsilon_decay)

        if ep >= 30 and ep % 15 == 0:
            val_m = evaluate_leadtime_policy(val_det_env, agent, n_episodes=20)
            score = val_m["reward"] - val_m["stockouts_per_month"] * 50.0
            print(
                f"Episode {ep:3d}/{episodes} | "
                f"Val Reward: {val_m['reward']:8.2f} | "
                f"Fill: {val_m['unit_fill_rate_pct']:5.1f}% | "
                f"Stockouts: {val_m['stockouts_per_month']:4.2f}/mo | "
                f"Turnover: {val_m['turnover']:5.2f} | "
                f"Holding: ${val_m['holding_cost_k_per_month']:.3f}K | "
                f"Eps: {agent.epsilon:.3f}",
                flush=True,
            )
            if score > best_score:
                best_score = score
                best_val_metrics = val_m
                best_episode = ep
                best_state_dict = {k: v.cpu().clone() for k, v in agent.model.state_dict().items()}

    if best_state_dict is None:
        best_state_dict = {k: v.cpu().clone() for k, v in agent.model.state_dict().items()}
        best_val_metrics = evaluate_leadtime_policy(val_det_env, agent, n_episodes=20)
        best_episode = episodes

    # Load best weights for variable-lead-time validation check
    agent.model.load_state_dict(best_state_dict, strict=True)
    val_var_metrics = evaluate_leadtime_policy(val_var_env, agent, n_episodes=20)

    ckpt_path = MODEL_DIR / f"{MODEL_VERSION}.pt"
    meta_path = MODEL_DIR / f"{MODEL_VERSION}.json"
    log_path = METRICS_DIR / "phase3_ddqn_leadtime_training_log.csv"

    torch.save(best_state_dict, ckpt_path)
    pd.DataFrame(training_log).to_csv(log_path, index=False)

    metadata = {
        "model_version": MODEL_VERSION,
        "checkpoint_file": f"models/{MODEL_VERSION}.pt",
        "training_log_file": "metrics/phase3_ddqn_leadtime_training_log.csv",
        "algorithm": "Double Deep Q-Network (Lead-Time-Aware)",
        "architecture": f"MLP({state_dim} -> 128 -> ReLU -> 128 -> ReLU -> {action_dim})",
        "state_dimension": state_dim,
        "state_feature_names": LEADTIME_STATE_FEATURES,
        "state_feature_order": {name: idx for idx, name in enumerate(LEADTIME_STATE_FEATURES)},
        "action_dimension": action_dim,
        "action_mapping": ACTION_MAPPING,
        "normalization": cfg["state_normalization"],
        "lead_time_assumptions": cfg["lead_time"],
        "demand_generation_methodology": (
            "Contiguous historical demand replay from data/features/features_daily_by_sku.csv "
            "using strict chronological splits (train <= 2018-04-20, val 2018-04-28..2018-06-15)."
        ),
        "reward_parameters": cfg["reward"],
        "training_configuration": hyperparams,
        "random_seeds": {"python": SEED, "numpy": SEED, "torch": SEED, "val_base_seed": 5000},
        "training_period": {"start": "2017-02-02", "end": "2018-04-20"},
        "validation_period": {"start": "2018-04-28", "end": "2018-06-15"},
        "training_episode_count": episodes,
        "best_checkpoint_episode": best_episode,
        "evaluation_methodology": "Greedy 20-episode validation replay (deterministic mean LT and parametric variable LT).",
        "validation_metrics_deterministic_lt": best_val_metrics,
        "validation_metrics_variable_lt": val_var_metrics,
        "forecast_model_version": "xgb_model_v2 (2.0.0)",
        "training_date": datetime.now(timezone.utc).isoformat(),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("=" * 72)
    print(f"Saved checkpoint : {ckpt_path}")
    print(f"Saved metadata   : {meta_path}")
    print(f"Saved train log  : {log_path}")
    print(f"Best Val (Det LT, ep {best_episode}): {best_val_metrics}")
    print(f"Best Val (Var LT, ep {best_episode}): {val_var_metrics}")
    print("=" * 72)


if __name__ == "__main__":
    main()
