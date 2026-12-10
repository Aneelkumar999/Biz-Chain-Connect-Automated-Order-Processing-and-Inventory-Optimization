"""Lead-time-aware Gymnasium inventory environment with historical demand replay."""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import xgboost as xgb
from gymnasium import spaces

from src.feature_engineering import (
    MODEL_FEATURES,
    add_sku_encoding,
    engineer_features,
    model_matrix,
)
from src.xgb_forecast import get_model_metadata, load_models

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_FILE = BASE_DIR / "config" / "rl_config.json"
LEAD_TIME_FILE = BASE_DIR / "data" / "lead_times.csv"
DAILY_DATA_FILE = BASE_DIR / "data" / "features" / "features_daily_by_sku.csv"

TRAIN_END_DATE = pd.Timestamp("2018-04-20")
VAL_START_DATE = pd.Timestamp("2018-04-28")
VAL_END_DATE = pd.Timestamp("2018-06-15")
TEST_START_DATE = pd.Timestamp("2018-06-23")

LEADTIME_STATE_FEATURES = [
    "on_hand_norm",
    "forecast_norm",
    "demand_std_norm",
    "in_transit_1_7_norm",
    "in_transit_8_14_norm",
    "in_transit_15_plus_norm",
    "lead_time_norm",
    "sku_norm",
]


@dataclass
class OutstandingOrder:
    sku: str
    quantity: int
    order_day: int
    expected_delivery_day: int
    remaining_lead_time: int


def load_rl_config() -> dict:
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def load_lead_time_table() -> dict[str, tuple[int, float]]:
    df = pd.read_csv(LEAD_TIME_FILE)
    return {
        str(row.sku): (int(row.lead_time_days), float(row.lead_time_std))
        for row in df.itertuples()
    }


@lru_cache(maxsize=4)
def load_split_trajectories(mode: str = "train") -> dict[str, dict[str, np.ndarray]]:
    """Build chronological per-SKU replay trajectories using Phase 1 features only."""
    raw = pd.read_csv(DAILY_DATA_FILE)
    feat = engineer_features(raw)
    meta = get_model_metadata()
    sku_ids = meta.get("sku_ids") or {}
    feat = feat.dropna(subset=[c for c in MODEL_FEATURES if c != "sku_id"])
    feat = add_sku_encoding(feat, sku_ids)
    feat = feat.sort_values(["sku", "date"]).reset_index(drop=True)

    if mode == "train":
        sub = feat[feat["date"] <= TRAIN_END_DATE]
    elif mode == "val":
        sub = feat[(feat["date"] >= VAL_START_DATE) & (feat["date"] <= VAL_END_DATE)]
    elif mode == "test":
        sub = feat[feat["date"] >= TEST_START_DATE]
    else:
        raise ValueError(f"Unsupported split mode: {mode}")

    models = load_models()
    log_target = meta.get("target_transform", "log1p") == "log1p"
    trajectories: dict[str, dict[str, np.ndarray]] = {}
    for sku, grp in sub.groupby("sku"):
        X = model_matrix(grp)
        dmat = xgb.DMatrix(X, feature_names=MODEL_FEATURES)
        raw_preds = np.mean([m.predict(dmat) for m in models], axis=0)
        forecasts = np.maximum(0.0, np.expm1(raw_preds) if log_target else raw_preds).astype(np.float32)
        trajectories[str(sku)] = {
            "qty": grp["qty"].values.astype(np.float32),
            "forecast": forecasts,
            "std": grp["roll_14_std"].fillna(0.0).values.astype(np.float32),
        }
    return trajectories


class LeadTimeInventoryEnv(gym.Env):
    """8D Lead-Time-Aware Inventory MDP with outstanding purchase order queue."""

    def __init__(
        self,
        mode: str = "train",
        variable_lead_time: bool = False,
        episode_length: int | None = None,
        custom_trajectory: dict | None = None,
    ):
        super().__init__()
        self.cfg = load_rl_config()
        env_cfg = self.cfg["environment"]
        rew_cfg = self.cfg["reward"]
        norm_cfg = self.cfg["state_normalization"]

        self.mode = mode
        self.variable_lead_time = variable_lead_time
        self.max_inventory = int(env_cfg["max_inventory"])
        self.episode_length = int(episode_length or env_cfg["episode_horizon_days"])
        self.action_step = int(env_cfg["action_step_units"])
        self.action_space = spaces.Discrete(int(env_cfg["num_actions"]))
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(len(LEADTIME_STATE_FEATURES),), dtype=np.float32
        )

        # Reward parameters from config/rl_config.json
        self.unit_sales_reward = float(rew_cfg["unit_sales_reward"])
        self.holding_cost_per_unit = float(rew_cfg["holding_cost_per_unit"])
        self.stockout_penalty_per_unit = float(rew_cfg["stockout_penalty_per_unit"])
        self.ordering_cost_per_order = float(rew_cfg["ordering_cost_per_order"])
        self.reward_scale = float(rew_cfg["reward_scale"])

        # Normalization constants
        self.on_hand_scale = float(norm_cfg["on_hand_scale"])
        self.forecast_scale = float(norm_cfg["forecast_scale"])
        self.std_scale = float(norm_cfg["demand_std_scale"])
        self.transit_scale = float(norm_cfg["in_transit_scale"])
        self.lt_scale = float(norm_cfg["lead_time_scale"])

        self.lead_times = load_lead_time_table()
        meta = get_model_metadata()
        self.sku_to_id = meta.get("sku_ids") or {s: i for i, s in enumerate(sorted(self.lead_times))}
        self.max_sku_id = max(1, max(self.sku_to_id.values()))
        self.custom_trajectory = custom_trajectory

        if self.custom_trajectory is None:
            self.trajectories = load_split_trajectories(self.mode)
            self.skus = sorted(self.trajectories.keys())
        else:
            self.trajectories = {}
            self.skus = [str(self.custom_trajectory["sku"])]

        self.sku: str = self.skus[0]
        self.day: int = 0
        self.start_idx: int = 0
        self.on_hand: float = 0.0
        self.reserved: float = 0.0
        self.order_queue: list[OutstandingOrder] = []
        self._traj: dict[str, np.ndarray] = {}

    @property
    def in_transit_total(self) -> int:
        return int(sum(o.quantity for o in self.order_queue))

    @property
    def inventory_position(self) -> float:
        return float(self.on_hand + self.in_transit_total - self.reserved)

    def _sample_lead_time(self) -> int:
        mean_lt, std_lt = self.lead_times.get(self.sku, (7, 0.0))
        if not self.variable_lead_time:
            return max(1, int(mean_lt))
        sampled = int(round(np.random.normal(mean_lt, std_lt)))
        return max(1, sampled)

    def _pipeline_buckets(self) -> tuple[int, int, int]:
        b1_7 = sum(o.quantity for o in self.order_queue if 1 <= o.remaining_lead_time <= 7)
        b8_14 = sum(o.quantity for o in self.order_queue if 8 <= o.remaining_lead_time <= 14)
        b15p = sum(o.quantity for o in self.order_queue if o.remaining_lead_time >= 15)
        return int(b1_7), int(b8_14), int(b15p)

    def _current_obs_inputs(self) -> tuple[float, float]:
        idx = min(self.start_idx + self.day, len(self._traj["forecast"]) - 1)
        return float(self._traj["forecast"][idx]), float(self._traj["std"][idx])

    def _build_state(self) -> np.ndarray:
        forecast, std = self._current_obs_inputs()
        b1_7, b8_14, b15p = self._pipeline_buckets()
        mean_lt, _ = self.lead_times.get(self.sku, (7, 0.0))
        sku_norm = float(self.sku_to_id.get(self.sku, 0) / self.max_sku_id)

        return np.array(
            [
                np.clip(self.on_hand / self.on_hand_scale, 0.0, 1.0),
                np.clip(forecast / self.forecast_scale, 0.0, 1.0),
                np.clip(std / self.std_scale, 0.0, 1.0),
                np.clip(b1_7 / self.transit_scale, 0.0, 1.0),
                np.clip(b8_14 / self.transit_scale, 0.0, 1.0),
                np.clip(b15p / self.transit_scale, 0.0, 1.0),
                np.clip(mean_lt / self.lt_scale, 0.0, 1.0),
                np.clip(sku_norm, 0.0, 1.0),
            ],
            dtype=np.float32,
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.custom_trajectory is not None:
            self.sku = str(self.custom_trajectory["sku"])
            self._traj = self.custom_trajectory
            self.start_idx = 0
            self.on_hand = float(self.custom_trajectory.get("initial_on_hand", 30.0))
            self.reserved = float(self.custom_trajectory.get("reserved", 0.0))
        else:
            self.sku = str(np.random.choice(self.skus))
            self._traj = self.trajectories[self.sku]
            max_start = max(0, len(self._traj["qty"]) - self.episode_length)
            self.start_idx = int(np.random.randint(0, max_start + 1)) if max_start > 0 else 0
            self.on_hand = float(np.random.randint(15, 60))
            self.reserved = 0.0

        self.day = 0
        self.order_queue = []
        return self._build_state(), {}

    def step(self, action: int):
        # 1. Receive scheduled deliveries at start of day t
        arrivals = 0
        remaining_orders: list[OutstandingOrder] = []
        for order in self.order_queue:
            order.remaining_lead_time -= 1
            if order.remaining_lead_time <= 0:
                arrivals += order.quantity
            else:
                remaining_orders.append(order)
        self.order_queue = remaining_orders
        if arrivals > 0:
            self.on_hand = float(min(self.max_inventory, self.on_hand + arrivals))

        # 2-3. Observe pre-demand inventory and forecast at day t
        forecast, _ = self._current_obs_inputs()

        # 4. Schedule new purchase order (cannot arrive on day t; L >= 1)
        requested_qty = int(action) * self.action_step
        headroom = max(0, int(self.max_inventory - self.inventory_position))
        ordered_qty = int(min(requested_qty, headroom))
        lead_time = None
        if ordered_qty > 0:
            lead_time = self._sample_lead_time()
            self.order_queue.append(
                OutstandingOrder(
                    sku=self.sku,
                    quantity=ordered_qty,
                    order_day=self.day,
                    expected_delivery_day=self.day + lead_time,
                    remaining_lead_time=lead_time,
                )
            )

        # 5-7. Process customer demand (strictly revealed after action selection)
        idx = min(self.start_idx + self.day, len(self._traj["qty"]) - 1)
        demand = float(max(0.0, self._traj["qty"][idx]))
        available = float(max(0.0, self.on_hand - self.reserved))
        sales = float(min(available, demand))
        unmet_demand = float(max(0.0, demand - sales))
        self.on_hand = float(max(0.0, self.on_hand - sales))

        # 8. Calculate reward
        holding_cost = self.holding_cost_per_unit * self.on_hand
        stockout_penalty = self.stockout_penalty_per_unit * unmet_demand
        ordering_cost = self.ordering_cost_per_order if ordered_qty > 0 else 0.0
        reward = self.reward_scale * (
            self.unit_sales_reward * sales - holding_cost - stockout_penalty - ordering_cost
        )

        # 9. Advance simulation day
        self.day += 1
        done = (self.day >= self.episode_length) or (
            self.start_idx + self.day >= len(self._traj["qty"])
        )
        next_state = self._build_state()

        return next_state, float(reward), done, False, {
            "sku": self.sku,
            "day": self.day - 1,
            "arrivals": arrivals,
            "ordered_qty": ordered_qty,
            "lead_time": lead_time,
            "in_transit": self.in_transit_total,
            "inventory_position": self.inventory_position,
            "on_hand": self.on_hand,
            "forecast": forecast,
            "demand": demand,
            "sales": sales,
            "unmet_demand": unmet_demand,
            "holding_cost": holding_cost,
            "stockout_penalty": stockout_penalty,
        }
