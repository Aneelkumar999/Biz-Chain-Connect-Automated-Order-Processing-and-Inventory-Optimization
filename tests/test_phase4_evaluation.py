"""Automated unit and integration tests for Phase 4 & Phase 4.1 evaluation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.api import app
from src.baseline_policies import (
    DDQN4DAblationPolicy,
    DDQNBaselinePolicy,
    LeadTimeDDQNPolicy,
    ROPMatchedActionPolicy,
    RuleROPPolicy,
    SSMatchedActionPolicy,
    SSPolicy,
    compute_train_ss_params,
    quantize_to_ddqn_action,
)
from src.evaluate_policies import (
    holm_bonferroni,
    run_paired_episode,
    sku_clustered_paired_stats,
    step_with_order_qty,
)
from src.rl_leadtime_env import LeadTimeInventoryEnv, load_split_trajectories


def _synthetic_traj_env(sku: str = "alimentos", init_inv: float = 10.0, forecast: float = 5.0, demand: float = 2.0):
    traj = {
        "sku": sku,
        "initial_on_hand": init_inv,
        "reserved": 0.0,
        "qty": np.full(15, demand, dtype=np.float32),
        "forecast": np.full(15, forecast, dtype=np.float32),
        "std": np.full(15, 1.0, dtype=np.float32),
    }
    env = LeadTimeInventoryEnv(mode="test", episode_length=15, custom_trajectory=traj)
    state, _ = env.reset()
    return env, state


def test_rop_ss_and_matched_action_quantization():
    assert quantize_to_ddqn_action(130, headroom=200) == 50
    assert quantize_to_ddqn_action(16, headroom=15) == 10
    assert quantize_to_ddqn_action(16, headroom=5) == 0

    env, state = _synthetic_traj_env(sku="alimentos", init_inv=10.0, forecast=5.0)
    rop = RuleROPPolicy()
    rop_ma = ROPMatchedActionPolicy()
    assert rop.select_order_qty(env, state) == 130
    assert rop_ma.select_order_qty(env, state) == 50

    step_with_order_qty(env, 50, forced_lt=7)
    assert env.in_transit_total == 50
    assert env.inventory_position == env.on_hand + 50

    ss_ma = SSMatchedActionPolicy(ss_params={"alimentos": (40.0, 66.0)})
    env2, s2 = _synthetic_traj_env(sku="alimentos", init_inv=25.0)
    # raw = 66 - 25 = 41 -> nearest in {0,10,20,30,40,50} is 40
    assert ss_ma.select_order_qty(env2, s2) == 40


def test_ss_params_and_evaluation_boundaries_no_leakage():
    ss_params = compute_train_ss_params(max_inventory=200)
    assert len(ss_params) == 53
    for s, S in ss_params.values():
        assert 0.0 <= s <= S <= 200.0

    te = load_split_trajectories("test")
    assert len(te) == 53
    assert all(len(v["qty"]) == 63 for v in te.values())


def test_paired_trajectories_identical_and_ablation_loads():
    test_trajs = load_split_trajectories("test")
    sku = "alimentos"
    lt_seq = [7] * len(test_trajs[sku]["qty"])

    rop = RuleROPPolicy()
    ddqn4 = DDQNBaselinePolicy("models/ddqn_baseline_v2.pt")
    ddqn4_ab = DDQN4DAblationPolicy("models/ddqn_4d_leadtime_ablation_v1.pt")
    ddqn8 = LeadTimeDDQNPolicy("models/ddqn_leadtime_v1.pt")

    s1, df1 = run_paired_episode(rop, sku, 30.0, lt_seq, test_trajs)
    s2, df2 = run_paired_episode(ddqn4, sku, 30.0, lt_seq, test_trajs)
    s3, df3 = run_paired_episode(ddqn4_ab, sku, 30.0, lt_seq, test_trajs)
    s4, df4 = run_paired_episode(ddqn8, sku, 30.0, lt_seq, test_trajs)

    assert np.allclose(df1["demand"].values, df2["demand"].values)
    assert np.allclose(df2["demand"].values, df3["demand"].values)
    assert np.allclose(df3["demand"].values, df4["demand"].values)
    assert s4 == run_paired_episode(ddqn8, sku, 30.0, lt_seq, test_trajs)[0]


def test_sku_clustered_bootstrap_and_holm_correction():
    a = np.array([10.0, 12.0, 14.0, 11.0, 13.0])
    b = np.array([8.0, 10.0, 11.0, 9.0, 10.0])

    st1 = sku_clustered_paired_stats(a, b, np.random.default_rng(42), n_boot=2000)
    st2 = sku_clustered_paired_stats(a, b, np.random.default_rng(42), n_boot=2000)
    assert st1 == st2
    assert st1["boot_ci95_low"] <= st1["mean_diff"] <= st1["boot_ci95_high"]

    adj = holm_bonferroni([0.001, 0.04, 0.03, 0.50])
    assert np.allclose(adj, [0.004, 0.09, 0.09, 0.50])


def test_outputs_clustered_counts_and_api_regression():
    for fname in [
        "metrics/phase4_policy_comparison.csv",
        "metrics/phase4_per_sku_metrics.csv",
        "metrics/phase4_statistical_analysis.csv",
        "metrics/phase4_evaluation_config.json",
        "metrics/phase4_experiment_log.csv",
        "files/PHASE4_EVALUATION_REPORT.md",
        "files/PHASE4_1_METHODOLOGY_AUDIT.md",
    ]:
        assert Path(fname).exists(), f"Missing output: {fname}"

    comp = pd.read_csv("metrics/phase4_policy_comparison.csv")
    assert (comp["n_skus"] == 53).all()
    assert (comp["n_episodes"] == 159).all()

    stat = pd.read_csv("metrics/phase4_statistical_analysis.csv")
    assert (stat["n_skus"] == 53).all()
    assert "wilcoxon_pvalue_holm" in stat.columns

    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        r = client.get("/reorder/beleza_saude?policy=DDQN_LEADTIME").json()
        assert r["decision_source"] == "Lead-Time Double DQN"
