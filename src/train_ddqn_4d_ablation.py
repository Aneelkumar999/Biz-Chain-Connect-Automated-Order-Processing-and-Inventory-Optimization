"""Phase 4.1 experimental 4D DDQN ablation trained in LeadTimeInventoryEnv.

Uses only the 4D state [on_hand_norm, forecast_norm, demand_std_norm, sku_norm]
(indices [0, 1, 2, 7] of the 8D LeadTimeInventoryEnv observation) with the same
150-episode training budget, seed=42, and hyperparameters as Phase 3.
Saves separately to models/ddqn_4d_leadtime_ablation_v1.{pt,json}.
"""
from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from src.dqn_agent import DoubleDQNAgent
from src.rl_leadtime_env import LeadTimeInventoryEnv

SEED = 42
AB_INDICES = [0, 1, 2, 7]  # [on_hand_norm, forecast_norm, demand_std_norm, sku_norm]
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"


def project_4d(obs8: np.ndarray) -> np.ndarray:
    return obs8[AB_INDICES].astype(np.float32)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    train_env = LeadTimeInventoryEnv(mode="train", variable_lead_time=False)
    val_env = LeadTimeInventoryEnv(mode="val", variable_lead_time=False)

    agent = DoubleDQNAgent(
        state_dim=4,
        action_dim=6,
        double_dqn=True,
        lr=0.0005,
        gamma=0.95,
        batch_size=64,
        min_replay_size=300,
        tau=0.005,
        memory_maxlen=30000,
    )

    episodes = 150
    best_score = -float("inf")
    best_state = None
    best_ep = 150

    for ep in range(1, episodes + 1):
        np.random.seed(SEED + ep)
        obs8, _ = train_env.reset()
        s = project_4d(obs8)
        done = False
        while not done:
            a = agent.act(s)
            next_obs8, r, done, _, _ = train_env.step(a)
            ns = project_4d(next_obs8)
            agent.remember(s, a, r, ns, done)
            agent.replay()
            s = ns
        agent.epsilon = max(agent.epsilon_min, agent.epsilon * agent.epsilon_decay)

        if ep >= 30 and ep % 15 == 0:
            rews, stks = [], []
            for vep in range(20):
                np.random.seed(5000 + vep)
                vo8, _ = val_env.reset()
                vs = project_4d(vo8)
                vdone = False
                vrew = 0.0
                vstk = 0
                steps = 0
                while not vdone:
                    va = agent.act(vs, greedy=True)
                    vo8, r, vdone, _, info = val_env.step(va)
                    vs = project_4d(vo8)
                    vrew += r
                    if info["unmet_demand"] > 0:
                        vstk += 1
                    steps += 1
                rews.append(vrew)
                stks.append(vstk / max(1e-6, steps / 30.0))
            score = float(np.mean(rews)) - float(np.mean(stks)) * 50.0
            if score > best_score:
                best_score = score
                best_ep = ep
                best_state = {k: v.cpu().clone() for k, v in agent.model.state_dict().items()}

    if best_state is None:
        best_state = {k: v.cpu().clone() for k, v in agent.model.state_dict().items()}

    ckpt = MODEL_DIR / "ddqn_4d_leadtime_ablation_v1.pt"
    meta_path = MODEL_DIR / "ddqn_4d_leadtime_ablation_v1.json"
    torch.save(best_state, ckpt)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_version": "ddqn_4d_leadtime_ablation_v1",
                "state_dimension": 4,
                "state_features": ["on_hand_norm", "forecast_norm", "demand_std_norm", "sku_norm"],
                "training_episodes": episodes,
                "best_checkpoint_episode": best_ep,
                "seed": SEED,
                "training_date": datetime.now(timezone.utc).isoformat(),
            },
            f,
            indent=2,
        )
    print(f"Saved 4D ablation checkpoint: {ckpt} (best ep {best_ep})")


if __name__ == "__main__":
    main()
