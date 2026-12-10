"""Inventory replenishment policies for Phase 4 paired evaluation.

Implements four policies evaluated under identical LeadTimeInventoryEnv dynamics:
  1. Rule-Based Reorder Point (ROP)
  2. Classical Continuous-Review (s, S) Policy (parameterized on Train split only)
  3. Phase 2 DDQN Baseline (4D state, models/ddqn_baseline_v2.pt)
  4. Phase 3 Lead-Time-Aware DDQN (8D state, models/ddqn_leadtime_v1.pt)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from src.dqn_agent import load_ddqn_checkpoint
from src.rl_leadtime_env import LeadTimeInventoryEnv, load_lead_time_table, load_split_trajectories


def compute_train_ss_params(max_inventory: int = 200) -> dict[str, tuple[float, float]]:
    """Compute (s, S) parameters strictly from training-period demand (<= 2018-04-20)."""
    train_trajs = load_split_trajectories("train")
    lead_times = load_lead_time_table()
    params: dict[str, tuple[float, float]] = {}

    for sku, traj in train_trajs.items():
        qty = traj["qty"]
        mu = float(np.mean(qty))
        sigma = float(np.std(qty))
        lt = float(lead_times.get(sku, (7, 0.0))[0])

        s = mu * lt + 1.65 * sigma * math.sqrt(max(1.0, lt))
        s = min(float(max_inventory - 10), max(0.0, s))
        S = min(float(max_inventory), s + max(10.0, 14.0 * mu))
        params[sku] = (round(s, 4), round(S, 4))

    return params


class RuleROPPolicy:
    """Conventional forecast-informed Reorder Point policy using inventory position."""

    name = "Rule-Based ROP"

    def __init__(self, safety_days: int = 7, cover_days: int = 14, min_safety: float = 5.0):
        self.safety_days = safety_days
        self.cover_days = cover_days
        self.min_safety = min_safety

    def select_order_qty(self, env: LeadTimeInventoryEnv, state: np.ndarray) -> int:
        forecast, _ = env._current_obs_inputs()
        lt = float(env.lead_times.get(env.sku, (7, 0.0))[0])
        safety_stock = max(self.min_safety, forecast * self.safety_days)
        rop = min(float(env.max_inventory), forecast * lt + safety_stock)
        target_s = min(float(env.max_inventory), rop + forecast * self.cover_days)

        inv_pos = env.inventory_position
        if inv_pos <= rop:
            need = max(0.0, target_s - inv_pos)
            return int(min(math.ceil(need), max(0, int(env.max_inventory - inv_pos))))
        return 0


class SSPolicy:
    """Classical (s, S) continuous-review policy parameterized on training data only."""

    name = "(s, S) Policy"

    def __init__(self, ss_params: dict[str, tuple[float, float]] | None = None):
        self.ss_params = ss_params or compute_train_ss_params()

    def select_order_qty(self, env: LeadTimeInventoryEnv, state: np.ndarray) -> int:
        s, S = self.ss_params[env.sku]
        inv_pos = env.inventory_position
        if inv_pos <= s:
            need = max(0.0, S - inv_pos)
            return int(min(math.ceil(need), max(0, int(env.max_inventory - inv_pos))))
        return 0


class DDQNBaselinePolicy:
    """Phase 2 4D Double DQN baseline (models/ddqn_baseline_v2.pt)."""

    name = "DDQN Baseline (4D)"

    def __init__(self, checkpoint_path: str = "models/ddqn_baseline_v2.pt"):
        self.model = load_ddqn_checkpoint(checkpoint_path, state_dim=4, action_dim=6, device="cpu")

    def build_4d_state(self, env: LeadTimeInventoryEnv) -> np.ndarray:
        forecast, std = env._current_obs_inputs()
        sku_norm = float(env.sku_to_id.get(env.sku, 0) / env.max_sku_id)
        inv_clamped = max(0.0, min(float(env.on_hand), 200.0))
        return np.array([inv_clamped, forecast, std, sku_norm], dtype=np.float32)

    def select_order_qty(self, env: LeadTimeInventoryEnv, state: np.ndarray) -> int:
        s4 = self.build_4d_state(env)
        with torch.no_grad():
            q_vals = self.model(torch.FloatTensor(s4).unsqueeze(0))
            action = int(torch.argmax(q_vals).item())
        return int(action * env.action_step)


class LeadTimeDDQNPolicy:
    """Phase 3 8D Lead-Time-Aware Double DQN (models/ddqn_leadtime_v1.pt)."""

    name = "Lead-Time DDQN (8D)"

    def __init__(self, checkpoint_path: str = "models/ddqn_leadtime_v1.pt"):
        self.model = load_ddqn_checkpoint(checkpoint_path, state_dim=8, action_dim=6, device="cpu")

    def select_order_qty(self, env: LeadTimeInventoryEnv, state: np.ndarray) -> int:
        assert state.shape == (8,), f"Expected 8D state, got {state.shape}"
        with torch.no_grad():
            q_vals = self.model(torch.FloatTensor(state).unsqueeze(0))
            action = int(torch.argmax(q_vals).item())
        return int(action * env.action_step)


def quantize_to_ddqn_action(
    raw_qty: int,
    headroom: int,
    actions: tuple[int, ...] = (0, 10, 20, 30, 40, 50),
) -> int:
    """Map a continuous order quantity to the nearest feasible discrete DDQN action."""
    feasible = [a for a in actions if a <= max(0, int(headroom))]
    if not feasible:
        return 0
    return int(min(feasible, key=lambda a: (abs(a - int(raw_qty)), -a)))


class ROPMatchedActionPolicy(RuleROPPolicy):
    """Rule-Based ROP quantized to the DDQN discrete action set {0, 10, 20, 30, 40, 50}."""

    name = "ROP_Matched_Action"

    def select_order_qty(self, env: LeadTimeInventoryEnv, state: np.ndarray) -> int:
        raw_qty = super().select_order_qty(env, state)
        headroom = max(0, int(env.max_inventory - env.inventory_position))
        return quantize_to_ddqn_action(raw_qty, headroom)


class SSMatchedActionPolicy(SSPolicy):
    """(s, S) Policy quantized to the DDQN discrete action set {0, 10, 20, 30, 40, 50}."""

    name = "SS_Matched_Action"

    def select_order_qty(self, env: LeadTimeInventoryEnv, state: np.ndarray) -> int:
        raw_qty = super().select_order_qty(env, state)
        headroom = max(0, int(env.max_inventory - env.inventory_position))
        return quantize_to_ddqn_action(raw_qty, headroom)


class DDQN4DAblationPolicy:
    """Experimental 4D DDQN trained inside LeadTimeInventoryEnv (no pipeline features)."""

    name = "DDQN 4D Ablation (LT-Trained)"
    AB_INDICES = [0, 1, 2, 7]

    def __init__(self, checkpoint_path: str = "models/ddqn_4d_leadtime_ablation_v1.pt"):
        self.model = load_ddqn_checkpoint(checkpoint_path, state_dim=4, action_dim=6, device="cpu")

    def select_order_qty(self, env: LeadTimeInventoryEnv, state: np.ndarray) -> int:
        s4 = state[self.AB_INDICES].astype(np.float32)
        with torch.no_grad():
            q_vals = self.model(torch.FloatTensor(s4).unsqueeze(0))
            action = int(torch.argmax(q_vals).item())
        return int(action * env.action_step)
