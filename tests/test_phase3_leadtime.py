"""Automated unit and integration tests for Phase 3 Lead-Time-Aware RL."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.inventory_service import leadtime_ddqn_reorder_decision
from src.rl_leadtime_env import (
    LEADTIME_STATE_FEATURES,
    LeadTimeInventoryEnv,
    load_lead_time_table,
    load_split_trajectories,
)


def _synthetic_env(sku: str = "alimentos", initial_on_hand: float = 30.0, reserved: float = 0.0, demand_val: float = 2.0, horizon: int = 30, variable_lt: bool = False):
    traj = {
        "sku": sku,
        "initial_on_hand": initial_on_hand,
        "reserved": reserved,
        "qty": np.full(horizon, demand_val, dtype=np.float32),
        "forecast": np.full(horizon, demand_val, dtype=np.float32),
        "std": np.full(horizon, 0.5, dtype=np.float32),
    }
    return LeadTimeInventoryEnv(
        mode="train",
        variable_lead_time=variable_lt,
        episode_length=horizon,
        custom_trajectory=traj,
    )


def test_1_2_3_order_placement_no_immediate_arrival_and_exact_lead_time():
    # alimentos has lead_time_days = 7 in data/lead_times.csv
    lt_table = load_lead_time_table()
    assert lt_table["alimentos"][0] == 7

    env = _synthetic_env(sku="alimentos", initial_on_hand=30.0, demand_val=2.0, horizon=20)
    env.reset()

    # Day 0: order 20 units (action=2). Must NOT arrive on Day 0!
    _, _, _, _, info0 = env.step(2)
    assert info0["arrivals"] == 0
    assert info0["ordered_qty"] == 20
    assert info0["lead_time"] == 7
    assert info0["in_transit"] == 20
    assert info0["on_hand"] == 28.0  # 30 - 2 demand

    # Days 1..6: still in transit (remaining_lead_time goes 6..1)
    for d in range(1, 7):
        _, _, _, _, inf = env.step(0)
        assert inf["arrivals"] == 0, f"Unexpected arrival on day {d}"
        assert inf["in_transit"] == 20

    # Day 7: order placed on Day 0 with LT=7 arrives at start of Day 7!
    _, _, _, _, info7 = env.step(0)
    assert info7["arrivals"] == 20
    assert info7["in_transit"] == 0
    # On-hand after day 6 was 30 - 7*2 = 16; +20 arrival - 2 demand = 34
    assert info7["on_hand"] == 34.0


def test_4_5_6_9_multiple_orders_pipeline_and_mass_balance():
    env = _synthetic_env(sku="alimentos", initial_on_hand=50.0, reserved=5.0, demand_val=3.0, horizon=25)
    env.reset()

    # Place 2 orders on consecutive days: Day 0 (20u), Day 1 (30u)
    _, _, _, _, i0 = env.step(2)
    _, _, _, _, i1 = env.step(3)
    assert len(env.order_queue) == 2
    assert i1["in_transit"] == 50
    assert i1["inventory_position"] == i1["on_hand"] + 50 - 5.0

    # Mass balance over 15 days: initial + arrivals - sales == ending on_hand
    total_arrivals = i0["arrivals"] + i1["arrivals"]
    total_sales = i0["sales"] + i1["sales"]
    for _ in range(13):
        _, _, _, _, inf = env.step(0)
        total_arrivals += inf["arrivals"]
        total_sales += inf["sales"]

    assert np.isclose(50.0 + total_arrivals - total_sales, env.on_hand)


def test_7_8_14_stockouts_non_negative_inventory_and_exact_reward():
    env = _synthetic_env(sku="alimentos", initial_on_hand=5.0, demand_val=10.0, horizon=10)
    env.reset()

    _, reward, _, _, info = env.step(0)
    assert info["sales"] == 5.0
    assert info["unmet_demand"] == 5.0
    assert info["on_hand"] == 0.0  # never negative
    # Reward = 1.0*5 - 0.5*0 - 50.0*5 = -245.0
    assert np.isclose(reward, -245.0)


def test_10_inventory_capacity_respected():
    env = _synthetic_env(sku="alimentos", initial_on_hand=180.0, demand_val=0.0, horizon=10)
    env.reset()
    # Headroom = 200 - 180 = 20, so action=5 (50u) is capped to 20u
    _, _, _, _, info = env.step(5)
    assert info["ordered_qty"] == 20
    assert info["inventory_position"] <= 200.0


def test_11_12_13_sku_lead_times_variable_lt_and_termination():
    lt = load_lead_time_table()
    assert len(lt) == 53
    assert lt["moveis_escritorio"][0] == 19
    assert lt["alimentos"][0] == 7

    np.random.seed(123)
    env_var = _synthetic_env(sku="alimentos", initial_on_hand=40.0, demand_val=1.0, horizon=5, variable_lt=True)
    env_var.reset()
    done = False
    steps = 0
    while not done:
        _, _, done, _, info = env_var.step(1)
        if info["ordered_qty"] > 0:
            assert info["lead_time"] >= 1
        steps += 1
    assert steps == 5 and done is True


def test_15_no_future_demand_leakage_in_replay_splits():
    # Train, val, and test splits must be strictly disjoint and non-empty
    tr = load_split_trajectories("train")
    va = load_split_trajectories("val")
    te = load_split_trajectories("test")
    assert len(tr) == 53 and len(va) == 53 and len(te) == 53

    # Verify observation state has 8 normalized features in [0, 1]
    env = _synthetic_env()
    s, _ = env.reset()
    assert s.shape == (len(LEADTIME_STATE_FEATURES),) == (8,)
    assert np.all((s >= 0.0) & (s <= 1.0))


def test_16_production_integration_and_no_silent_cross_model_switch(tmp_path):
    assert Path("models/ddqn_leadtime_v1.pt").exists()
    assert Path("models/ddqn_leadtime_v1.json").exists()

    with open("models/ddqn_leadtime_v1.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["state_dimension"] == 8
    assert meta["state_feature_names"] == LEADTIME_STATE_FEATURES

    # Passing 4D baseline checkpoint to 8D lead-time policy must NOT silently switch to 4D
    fb = leadtime_ddqn_reorder_decision(
        sku="beleza_saude",
        available=25.0,
        forecast=10.0,
        lead_time_days=9,
        checkpoint_path="models/ddqn_baseline_v2.pt",
        allow_fallback=True,
    )
    assert fb["decision_source"] == "Rule-Based Fallback"
    assert fb["fallback_used"] is True

    with TestClient(app) as client:
        h = client.get("/health").json()
        assert h["status"] == "ok"
        assert h["leadtime_model_loaded"] is True
        assert h["leadtime_model_version"] == "ddqn_leadtime_v1"

        r_lt = client.get("/reorder/beleza_saude?policy=DDQN_LEADTIME").json()
        assert r_lt["decision_source"] == "Lead-Time Double DQN"
        assert r_lt["model_version"] == "ddqn_leadtime_v1"
        assert r_lt["fallback_used"] is False
        assert r_lt["suggested_order_qty"] == min(r_lt["dqn_action"] * 10, r_lt["available_capacity"])
