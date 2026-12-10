"""Automated unit and integration tests for Phase 2 DDQN repair and integration."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from src.api import app
from src.dqn_agent import DoubleDQN, DoubleDQNAgent, load_ddqn_checkpoint
from src.inventory_service import (
    build_rl_state,
    dqn_reorder_decision,
    get_dqn_status,
    latest_feature_rows,
    predict_demand,
    training_sku_ids,
)
from src.rl_inventory_env import InventoryEnv


def test_1_2_3_4_canonical_architecture_and_action_selection():
    env = InventoryEnv()
    assert env.observation_space.shape == (4,)
    assert env.action_space.n == 6

    net = DoubleDQN(state_dim=4, action_dim=6)
    x = torch.zeros((1, 4), dtype=torch.float32)
    out = net(x)
    assert out.shape == (1, 6)

    agent = DoubleDQNAgent(state_dim=4, action_dim=6, double_dqn=True)
    action = agent.act(np.array([25.0, 5.0, 2.0, 0.5], dtype=np.float32), greedy=True)
    assert isinstance(action, int) and 0 <= action < 6


def test_5_6_checkpoint_save_and_strict_reload(tmp_path):
    agent = DoubleDQNAgent(state_dim=4, action_dim=6, double_dqn=True)
    ckpt = tmp_path / "temp_ddqn.pt"
    torch.save(agent.model.state_dict(), ckpt)

    loaded = load_ddqn_checkpoint(ckpt, state_dim=4, action_dim=6)
    test_state = torch.FloatTensor([[30.0, 4.5, 1.2, 0.25]])
    with torch.no_grad():
        assert torch.allclose(agent.model(test_state), loaded(test_state))


def test_7_incompatible_6d_checkpoint_rejected():
    legacy_6d = Path("models/dqn_model.pt")
    assert legacy_6d.exists()
    with pytest.raises(RuntimeError, match="Incompatible DDQN checkpoint"):
        load_ddqn_checkpoint(legacy_6d, state_dim=4, action_dim=6)


def test_8_9_model_loading_failure_and_fallback_transparency(tmp_path):
    missing_path = str(tmp_path / "missing_model.pt")
    status_missing = get_dqn_status(missing_path)
    assert status_missing["status"] == "unavailable"
    assert status_missing["model_loaded"] is False

    status_invalid = get_dqn_status("models/dqn_model.pt")
    assert status_invalid["status"] == "invalid_checkpoint"
    assert status_invalid["model_loaded"] is False
    assert status_invalid["error"] is not None

    # Fallback must be explicitly labeled as fallback, never Double DQN
    fb = dqn_reorder_decision(
        sku="beleza_saude",
        available=20.0,
        forecast=5.0,
        lead_time_days=9,
        checkpoint_path=missing_path,
        allow_fallback=True,
    )
    assert fb["decision_source"] == "Rule-Based Fallback"
    assert fb["policy"] == "Rule-Based Fallback"
    assert fb["model_loaded"] is False
    assert fb["fallback_used"] is True
    assert "unavailable" in fb["fallback_reason"]

    with pytest.raises(RuntimeError):
        dqn_reorder_decision(
            sku="beleza_saude",
            available=20.0,
            forecast=5.0,
            lead_time_days=9,
            checkpoint_path=missing_path,
            allow_fallback=False,
        )


def test_10_11_forecast_to_rl_state_and_all_53_skus():
    sku_ids = training_sku_ids()
    assert len(sku_ids) == 53

    latest = latest_feature_rows()
    assert len(latest) == 53
    assert (latest["sku_id"] >= 0).all()

    forecasts = predict_demand(latest)
    assert len(forecasts) == 53
    assert np.all(forecasts >= 0.0)

    state = build_rl_state("beleza_saude", available=45.0, forecast=float(forecasts[0]))
    assert state.shape == (4,)
    assert state.dtype == np.float32
    assert 0.0 <= state[0] <= 200.0
    assert 0.0 <= state[3] <= 1.0


def test_12_13_14_api_health_reorder_and_non_negative_quantities():
    assert Path("models/ddqn_baseline_v2.pt").exists()
    assert Path("models/ddqn_baseline_v2.json").exists()

    with open("models/ddqn_baseline_v2.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["state_dimension"] == 4
    assert meta["action_dimension"] == 6

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["status"] == "ok"
        assert hdata["ddqn_status"] == "loaded"
        assert hdata["model_loaded"] is True
        assert hdata["model_version"] == "ddqn_baseline_v2"

        ro_dqn = client.get("/reorder/beleza_saude?policy=DQN")
        assert ro_dqn.status_code == 200
        d = ro_dqn.json()
        assert d["requested_policy"] == "DQN"
        assert d["decision_source"] == "Double DQN"
        assert d["model_loaded"] is True
        assert d["fallback_used"] is False
        assert d["dqn_action"] in [0, 1, 2, 3, 4, 5]
        assert d["suggested_order_qty"] == d["dqn_action"] * 10
        assert d["suggested_order_qty"] >= 0

        ro_rule = client.get("/reorder/beleza_saude?policy=RULE")
        assert ro_rule.status_code == 200
        r = ro_rule.json()
        assert r["decision_source"] == "RULE"
        assert r["suggested_order_qty"] >= 0

        summary = client.get("/dashboard/summary?policy=DQN")
        assert summary.status_code == 200
        rows = summary.json()
        assert len(rows) == 53
        assert all(row["suggested_order_qty"] >= 0 for row in rows)
        assert all(row["decision_source"] == "Double DQN" for row in rows)
