"""Phase 4 / 4.1 rigorous paired evaluation & SKU-clustered statistical validation.

Evaluates 7 policies on the untouched chronological holdout (2018-06-23 .. 2018-08-24,
63 continuous days per SKU x 53 SKUs x 3 seeds = 159 paired episodes/policy):
  1. Rule-Based ROP (continuous)
  2. ROP_Matched_Action (quantized to {0, 10, 20, 30, 40, 50})
  3. (s, S) Policy (continuous, Train-only parameters)
  4. SS_Matched_Action (quantized to {0, 10, 20, 30, 40, 50})
  5. DDQN Baseline (4D) (Phase 2, 0-LT trained)
  6. DDQN 4D Ablation (LT-Trained) (Phase 4.1, LT-trained 4D without transit buckets)
  7. Lead-Time DDQN (8D) (Phase 3, LT-trained 8D with transit buckets)
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.baseline_policies import (
    DDQN4DAblationPolicy,
    DDQNBaselinePolicy,
    LeadTimeDDQNPolicy,
    ROPMatchedActionPolicy,
    RuleROPPolicy,
    SSMatchedActionPolicy,
    SSPolicy,
    compute_train_ss_params,
)
from src.rl_leadtime_env import (
    LeadTimeInventoryEnv,
    OutstandingOrder,
    load_rl_config,
    load_split_trajectories,
)

BASE_DIR = Path(__file__).resolve().parent.parent
METRICS_DIR = BASE_DIR / "metrics"
FIG_DIR = BASE_DIR / "figures" / "phase4"
REPORT_PATH = BASE_DIR / "files" / "PHASE4_EVALUATION_REPORT.md"

EVAL_SEEDS = [101, 202, 303]
STAT_SEED = 42
BOOTSTRAP_RESAMPLES = 10000

PRIMARY_METRICS = ["unit_fill_rate_pct", "total_inventory_cost", "total_reward"]
SECONDARY_METRICS = [
    "cycle_service_level_pct",
    "stockouts_per_month",
    "unmet_demand",
    "inventory_turnover",
    "avg_inventory",
    "monthly_holding_cost",
]
ALL_METRICS = PRIMARY_METRICS + SECONDARY_METRICS


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down multiple-comparison adjustment."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def step_with_order_qty(env: LeadTimeInventoryEnv, order_qty: int, forced_lt: int | None = None):
    """Execute one daily transition in LeadTimeInventoryEnv for an arbitrary integer order_qty."""
    arrivals = 0
    remaining_orders: list[OutstandingOrder] = []
    for order in env.order_queue:
        order.remaining_lead_time -= 1
        if order.remaining_lead_time <= 0:
            arrivals += order.quantity
        else:
            remaining_orders.append(order)
    env.order_queue = remaining_orders
    if arrivals > 0:
        env.on_hand = float(min(env.max_inventory, env.on_hand + arrivals))

    forecast, _ = env._current_obs_inputs()

    headroom = max(0, int(env.max_inventory - env.inventory_position))
    ordered_qty = int(min(max(0, int(order_qty)), headroom))
    lead_time = None
    if ordered_qty > 0:
        lead_time = int(forced_lt) if forced_lt is not None else env._sample_lead_time()
        env.order_queue.append(
            OutstandingOrder(
                sku=env.sku,
                quantity=ordered_qty,
                order_day=env.day,
                expected_delivery_day=env.day + lead_time,
                remaining_lead_time=lead_time,
            )
        )

    idx = min(env.start_idx + env.day, len(env._traj["qty"]) - 1)
    demand = float(max(0.0, env._traj["qty"][idx]))
    available = float(max(0.0, env.on_hand - env.reserved))
    sales = float(min(available, demand))
    unmet_demand = float(max(0.0, demand - sales))
    env.on_hand = float(max(0.0, env.on_hand - sales))

    holding_cost = env.holding_cost_per_unit * env.on_hand
    stockout_penalty = env.stockout_penalty_per_unit * unmet_demand
    ordering_cost = env.ordering_cost_per_order if ordered_qty > 0 else 0.0
    reward = env.reward_scale * (
        env.unit_sales_reward * sales - holding_cost - stockout_penalty - ordering_cost
    )

    env.day += 1
    done = (env.day >= env.episode_length) or (env.start_idx + env.day >= len(env._traj["qty"]))
    next_state = env._build_state()

    return next_state, float(reward), done, {
        "day": env.day - 1,
        "arrivals": arrivals,
        "ordered_qty": ordered_qty,
        "lead_time": lead_time,
        "in_transit": env.in_transit_total,
        "inventory_position": env.inventory_position,
        "on_hand": env.on_hand,
        "available_pre_demand": available,
        "forecast": forecast,
        "demand": demand,
        "sales": sales,
        "unmet_demand": unmet_demand,
        "holding_cost": holding_cost,
        "stockout_penalty": stockout_penalty,
    }


def run_paired_episode(
    policy,
    sku: str,
    initial_on_hand: float,
    lt_sequence: list[int],
    test_trajs: dict,
) -> tuple[dict, pd.DataFrame]:
    """Run one deterministic paired 63-day holdout episode for a single SKU and policy."""
    traj = test_trajs[sku]
    horizon = len(traj["qty"])
    custom = {
        "sku": sku,
        "initial_on_hand": initial_on_hand,
        "reserved": 0.0,
        "qty": traj["qty"],
        "forecast": traj["forecast"],
        "std": traj["std"],
    }
    env = LeadTimeInventoryEnv(
        mode="test", variable_lead_time=False, episode_length=horizon, custom_trajectory=custom
    )
    state, _ = env.reset()
    done = False

    tot_sales = tot_demand = tot_unmet = tot_inv = tot_hold = tot_pen = tot_rew = 0.0
    stockout_days = 0
    steps = 0
    daily_rows = []

    while not done:
        order_qty = policy.select_order_qty(env, state)
        forced_lt = lt_sequence[steps]
        next_state, reward, done, info = step_with_order_qty(env, order_qty, forced_lt=forced_lt)

        tot_sales += info["sales"]
        tot_demand += info["demand"]
        tot_unmet += info["unmet_demand"]
        tot_inv += info["on_hand"]
        tot_hold += info["holding_cost"]
        tot_pen += info["stockout_penalty"]
        tot_rew += reward
        if info["unmet_demand"] > 0:
            stockout_days += 1

        daily_rows.append({
            "day": info["day"],
            "on_hand": info["on_hand"],
            "available_pre_demand": info["available_pre_demand"],
            "demand": info["demand"],
            "forecast": info["forecast"],
            "ordered_qty": info["ordered_qty"],
            "in_transit": info["in_transit"],
            "cum_reward": tot_rew,
        })
        state = next_state
        steps += 1

    months = max(1e-6, steps / 30.0)
    avg_inv = tot_inv / steps if steps else 0.0
    summary = {
        "sku": sku,
        "steps": steps,
        "unit_fill_rate_pct": (tot_sales / tot_demand * 100.0) if tot_demand > 0 else 100.0,
        "cycle_service_level_pct": ((steps - stockout_days) / steps * 100.0) if steps else 100.0,
        "stockouts_per_month": stockout_days / months,
        "unmet_demand": tot_unmet,
        "inventory_turnover": (tot_sales / avg_inv) if avg_inv > 0 else 0.0,
        "avg_inventory": avg_inv,
        "monthly_holding_cost": tot_hold / months,
        "total_inventory_cost": tot_hold + tot_pen,
        "total_reward": tot_rew,
    }
    return summary, pd.DataFrame(daily_rows)


def sku_clustered_paired_stats(
    sku_a: np.ndarray,
    sku_b: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = BOOTSTRAP_RESAMPLES,
) -> dict:
    """Compute SKU-clustered paired statistics over n=53 SKU-level means (each averaging 3 seeds)."""
    diff = np.asarray(sku_a, dtype=np.float64) - np.asarray(sku_b, dtype=np.float64)
    n_skus = len(diff)
    mean_d = float(np.mean(diff))
    std_d = float(np.std(diff, ddof=1)) if n_skus > 1 else 0.0
    cohen_dz = mean_d / std_d if std_d > 0 else 0.0

    # Cluster bootstrap: resample SKUs (keeping all 3 seeds per sampled SKU -> identical SKU mean weight)
    idx = rng.integers(0, n_skus, size=(n_boot, n_skus))
    boot_means = np.mean(diff[idx], axis=1)
    boot_low, boot_high = np.percentile(boot_means, [2.5, 97.5])

    # Non-parametric Wilcoxon signed-rank test on the 53 SKU-level paired differences
    nonzero = diff[diff != 0]
    if len(nonzero) > 0:
        w_stat, w_p = stats.wilcoxon(diff)
    else:
        w_stat, w_p = 0.0, 1.0

    return {
        "n_skus": n_skus,
        "mean_diff": round(mean_d, 4),
        "std_diff": round(std_d, 4),
        "boot_ci95_low": round(float(boot_low), 4),
        "boot_ci95_high": round(float(boot_high), 4),
        "wilcoxon_stat": round(float(w_stat), 4),
        "wilcoxon_pvalue_raw": float(w_p),
        "cohens_dz": round(float(cohen_dz), 4),
    }


def generate_figures(
    per_sku_df: pd.DataFrame,
    stat_df: pd.DataFrame,
    sample_trajs: dict[str, pd.DataFrame],
) -> list[str]:
    """Generate publication-quality figures in figures/phase4/ using SKU-level (n=53) distributions."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    order = [
        "Rule-Based ROP",
        "ROP_Matched_Action",
        "(s, S) Policy",
        "SS_Matched_Action",
        "DDQN Baseline (4D)",
        "DDQN 4D Ablation (LT-Trained)",
        "Lead-Time DDQN (8D)",
    ]
    generated: list[str] = []

    def save_bar(metric: str, ylabel: str, title: str, fname: str):
        plt.figure(figsize=(10.5, 5.2))
        ax = sns.barplot(
            data=per_sku_df,
            x="policy",
            y=metric,
            order=order,
            hue="policy",
            palette="Set2",
            legend=False,
            errorbar=("ci", 95),
        )
        ax.set_xlabel("Inventory Policy (63-Day Holdout, n=53 SKU Clusters)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        p = FIG_DIR / fname
        plt.savefig(p, dpi=300)
        plt.close()
        generated.append(str(p.relative_to(BASE_DIR).as_posix()))

    save_bar("unit_fill_rate_pct", "Unit Fill Rate (%)", "Unit Fill Rate Across Policies (Det. LT, n=53 SKUs)", "fig1_unit_fill_rate.png")
    save_bar("stockouts_per_month", "Stockout Days / Month", "Monthly Stockouts Across Policies (Det. LT, n=53 SKUs)", "fig2_stockouts_per_month.png")
    save_bar("inventory_turnover", "Inventory Turnover Ratio", "Inventory Turnover Across Policies (Det. LT, n=53 SKUs)", "fig3_inventory_turnover.png")
    save_bar("monthly_holding_cost", "Monthly Holding Cost (cost units/mo)", "Monthly Holding Cost Across Policies (Det. LT, n=53 SKUs)", "fig4_monthly_holding_cost.png")
    save_bar("total_inventory_cost", "Total Cost (cost units / 63-day episode)", "Total Inventory Cost Across Policies (Det. LT, n=53 SKUs)", "fig5_total_inventory_cost.png")
    save_bar("total_reward", "Cumulative Episode Reward", "Cumulative Reward Across Policies (Det. LT, n=53 SKUs)", "fig7_cumulative_reward.png")

    # Fig 6: SKU-wise heatmap
    top_skus = (
        per_sku_df[per_sku_df["policy"] == "Lead-Time DDQN (8D)"]
        .sort_values("unmet_demand", ascending=False)["sku"]
        .head(20)
        .tolist()
    )
    piv = per_sku_df[per_sku_df["sku"].isin(top_skus)].pivot(index="sku", columns="policy", values="unit_fill_rate_pct")[order]
    plt.figure(figsize=(13, 8))
    sns.heatmap(piv, annot=True, fmt=".1f", cmap="YlGnBu", cbar_kws={"label": "Unit Fill Rate (%)"})
    plt.title("SKU-Wise Unit Fill Rate (%) — 63-Day Holdout (Top 20 High-Unmet SKUs)")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    p6 = FIG_DIR / "fig6_sku_performance_heatmap.png"
    plt.savefig(p6, dpi=300)
    plt.close()
    generated.append(str(p6.relative_to(BASE_DIR).as_posix()))

    # Fig 8: Inventory trajectory
    plt.figure(figsize=(10.5, 5.2))
    for pname in ["Rule-Based ROP", "ROP_Matched_Action", "DDQN Baseline (4D)", "Lead-Time DDQN (8D)"]:
        if pname in sample_trajs:
            plt.plot(sample_trajs[pname]["day"], sample_trajs[pname]["on_hand"], label=pname, linewidth=2)
    plt.xlabel("Holdout Day (2018-06-23 .. 2018-08-24, 63 days)")
    plt.ylabel("Ending On-Hand Inventory (units)")
    plt.title("On-Hand Inventory Trajectory (SKU: beleza_saude, Seed 101, Det. LT)")
    plt.legend()
    plt.tight_layout()
    p8 = FIG_DIR / "fig8_inventory_trajectory.png"
    plt.savefig(p8, dpi=300)
    plt.close()
    generated.append(str(p8.relative_to(BASE_DIR).as_posix()))

    # Fig 9: Demand vs Available Inventory
    lt_traj = sample_trajs["Lead-Time DDQN (8D)"]
    plt.figure(figsize=(10.5, 5))
    plt.plot(lt_traj["day"], lt_traj["available_pre_demand"], label="Available On-Hand (Pre-Demand)", color="#1f77b4", linewidth=2)
    plt.bar(lt_traj["day"], lt_traj["demand"], label="Actual Daily Demand", color="#ff7f0e", alpha=0.55)
    plt.xlabel("Holdout Day (63 days)")
    plt.ylabel("Units")
    plt.title("Actual Demand vs. Available Inventory — Lead-Time DDQN (8D) (beleza_saude)")
    plt.legend()
    plt.tight_layout()
    p9 = FIG_DIR / "fig9_demand_vs_inventory.png"
    plt.savefig(p9, dpi=300)
    plt.close()
    generated.append(str(p9.relative_to(BASE_DIR).as_posix()))

    # Fig 10: Cluster-bootstrap 95% CI plot for Total Reward
    sub_ci = stat_df[stat_df["metric"] == "total_reward"].copy()
    plt.figure(figsize=(10, 5))
    y_pos = np.arange(len(sub_ci))
    errs = np.vstack([sub_ci["mean_diff"] - sub_ci["boot_ci95_low"], sub_ci["boot_ci95_high"] - sub_ci["mean_diff"]])
    plt.errorbar(sub_ci["mean_diff"], y_pos, xerr=errs, fmt="o", color="#C44E52", capsize=5, markersize=8)
    plt.axvline(0.0, color="black", linestyle="--", linewidth=1)
    plt.yticks(y_pos, sub_ci["comparison"])
    plt.xlabel("Paired SKU-Clustered Mean Reward Difference (10,000 Bootstrap Replicates)")
    plt.title("Cluster-Bootstrap 95% CIs on SKU-Level Paired Reward Differences (n=53 SKUs)")
    plt.tight_layout()
    p10 = FIG_DIR / "fig10_statistical_ci.png"
    plt.savefig(p10, dpi=300)
    plt.close()
    generated.append(str(p10.relative_to(BASE_DIR).as_posix()))

    # Fig 11: Matched-action vs Continuous ROP & (s,S)
    sub_ma = per_sku_df[per_sku_df["policy"].isin(["Rule-Based ROP", "ROP_Matched_Action", "(s, S) Policy", "SS_Matched_Action", "Lead-Time DDQN (8D)"])]
    plt.figure(figsize=(9.5, 5))
    sns.barplot(data=sub_ma, x="policy", y="total_reward", hue="policy", palette="muted", legend=False, errorbar=("ci", 95))
    plt.xlabel("Policy (Continuous vs. {0..50} Matched-Action)")
    plt.ylabel("Mean Total Reward (63-Day Holdout)")
    plt.title("Effect of Action Quantization: Continuous vs. Matched-Action Baselines (n=53 SKUs)")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    p11 = FIG_DIR / "fig11_matched_action_vs_continuous.png"
    plt.savefig(p11, dpi=300)
    plt.close()
    generated.append(str(p11.relative_to(BASE_DIR).as_posix()))

    # Fig 12: SKU-level paired difference distribution (Lead-Time 8D vs DDQN 4D & ROP_Matched)
    piv_rew = per_sku_df.pivot(index="sku", columns="policy", values="total_reward")
    d_vs_4d = piv_rew["Lead-Time DDQN (8D)"] - piv_rew["DDQN Baseline (4D)"]
    d_vs_ma = piv_rew["Lead-Time DDQN (8D)"] - piv_rew["ROP_Matched_Action"]
    plt.figure(figsize=(9.5, 5))
    sns.histplot(d_vs_4d, kde=True, color="#55A868", alpha=0.45, label="8D LT-DDQN minus 4D DDQN Baseline")
    sns.histplot(d_vs_ma, kde=True, color="#4C72B0", alpha=0.45, label="8D LT-DDQN minus ROP_Matched_Action")
    plt.axvline(0.0, color="black", linestyle="--", linewidth=1)
    plt.xlabel("SKU-Level Paired Reward Difference (n=53 SKUs)")
    plt.ylabel("Number of SKUs")
    plt.title("Distribution of SKU-Level Paired Reward Differences (63-Day Holdout)")
    plt.legend()
    plt.tight_layout()
    p12 = FIG_DIR / "fig12_sku_paired_differences.png"
    plt.savefig(p12, dpi=300)
    plt.close()
    generated.append(str(p12.relative_to(BASE_DIR).as_posix()))

    return generated


def main():
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("BizChainConnect Phase 4.1: Paired Evaluation & SKU-Clustered Statistics")
    print("=" * 72)

    test_trajs = load_split_trajectories("test")
    skus = sorted(test_trajs.keys())
    env_ref = LeadTimeInventoryEnv(mode="test", variable_lead_time=False)
    ss_params = compute_train_ss_params(max_inventory=env_ref.max_inventory)

    policies = [
        RuleROPPolicy(),
        ROPMatchedActionPolicy(),
        SSPolicy(ss_params=ss_params),
        SSMatchedActionPolicy(ss_params=ss_params),
        DDQNBaselinePolicy("models/ddqn_baseline_v2.pt"),
        DDQN4DAblationPolicy("models/ddqn_4d_leadtime_ablation_v1.pt"),
        LeadTimeDDQNPolicy("models/ddqn_leadtime_v1.pt"),
    ]

    all_rows = []
    sample_trajs: dict[str, pd.DataFrame] = {}

    for lt_mode, variable_lt in [("deterministic_mean_lt", False), ("parametric_variable_lt", True)]:
        for seed in EVAL_SEEDS:
            for sku_idx, sku in enumerate(skus):
                rng = np.random.default_rng(seed * 1000 + sku_idx)
                init_inv = float(rng.integers(15, 60))
                mean_lt, std_lt = env_ref.lead_times.get(sku, (7, 0.0))
                horizon = len(test_trajs[sku]["qty"])
                if variable_lt:
                    lt_seq = [max(1, int(round(rng.normal(mean_lt, std_lt)))) for _ in range(horizon)]
                else:
                    lt_seq = [max(1, int(mean_lt)) for _ in range(horizon)]

                for pol in policies:
                    summary, daily_df = run_paired_episode(pol, sku, init_inv, lt_seq, test_trajs)
                    summary["policy"] = pol.name
                    summary["seed"] = seed
                    summary["lt_regime"] = lt_mode
                    all_rows.append(summary)

                    if lt_mode == "deterministic_mean_lt" and seed == EVAL_SEEDS[0] and sku == "beleza_saude":
                        sample_trajs[pol.name] = daily_df

    exp_all_df = pd.DataFrame(all_rows)
    exp_all_df.to_csv(METRICS_DIR / "phase4_experiment_log.csv", index=False)

    # Aggregate to 53 SKU-level means per (lt_regime, policy)
    sku_agg_df = (
        exp_all_df.groupby(["lt_regime", "sku", "policy"], as_index=False)[ALL_METRICS]
        .mean()
        .round(4)
    )
    det_sku_df = sku_agg_df[sku_agg_df["lt_regime"] == "deterministic_mean_lt"].copy()
    det_sku_df.to_csv(METRICS_DIR / "phase4_per_sku_metrics.csv", index=False)

    # Policy summary across the 53 SKU clusters
    comp_rows = []
    for (lt_mode, pname), grp in sku_agg_df.groupby(["lt_regime", "policy"]):
        row = {"lt_regime": lt_mode, "policy": pname, "n_skus": len(grp), "n_episodes": len(grp) * len(EVAL_SEEDS)}
        for col in ALL_METRICS:
            row[f"{col}_mean"] = round(float(grp[col].mean()), 4)
            row[f"{col}_std"] = round(float(grp[col].std(ddof=1)), 4)
        comp_rows.append(row)
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(METRICS_DIR / "phase4_policy_comparison.csv", index=False)

    # SKU-clustered paired comparisons (n=53 SKUs) with Holm-Bonferroni correction
    comparisons = [
        ("Lead-Time DDQN (8D)", "DDQN Baseline (4D)"),
        ("Lead-Time DDQN (8D)", "Rule-Based ROP"),
        ("Lead-Time DDQN (8D)", "(s, S) Policy"),
        ("DDQN Baseline (4D)", "Rule-Based ROP"),
        ("Lead-Time DDQN (8D)", "ROP_Matched_Action"),
        ("Lead-Time DDQN (8D)", "DDQN 4D Ablation (LT-Trained)"),
    ]
    boot_rng = np.random.default_rng(STAT_SEED)
    stat_rows = []
    for m in ALL_METRICS:
        piv = det_sku_df.pivot(index="sku", columns="policy", values=m).loc[skus]
        raw_pvals = []
        temp_rows = []
        for pol_a, pol_b in comparisons:
            st = sku_clustered_paired_stats(piv[pol_a].values, piv[pol_b].values, boot_rng)
            raw_pvals.append(st["wilcoxon_pvalue_raw"])
            temp_rows.append({
                "comparison": f"{pol_a} vs {pol_b}",
                "metric_family": "primary" if m in PRIMARY_METRICS else "secondary",
                "metric": m,
                **st,
            })
        adj_pvals = holm_bonferroni(raw_pvals)
        for row, adj_p in zip(temp_rows, adj_pvals):
            row["wilcoxon_pvalue_holm"] = float(adj_p)
            row["significant_holm_p05"] = bool(adj_p < 0.05)
            stat_rows.append(row)

    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(METRICS_DIR / "phase4_statistical_analysis.csv", index=False)

    cfg = {
        "evaluation_period": {"start": "2018-06-23", "end": "2018-08-24", "days_per_sku": 63},
        "phase1_forecast_test_period": {"start": "2018-06-23", "end": "2018-08-17", "days_per_sku": 56},
        "n_skus": len(skus),
        "seeds": EVAL_SEEDS,
        "statistical_seed": STAT_SEED,
        "paired_episodes_per_policy_per_regime": len(skus) * len(EVAL_SEEDS),
        "statistical_unit": "53 SKU-level paired means (each averaging 3 seeds)",
        "multiple_comparison_correction": "Holm-Bonferroni step-down per metric across 6 comparisons",
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "rl_config": load_rl_config(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(METRICS_DIR / "phase4_evaluation_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    figs = generate_figures(det_sku_df, stat_df, sample_trajs)

    det_comp = comp_df[comp_df["lt_regime"] == "deterministic_mean_lt"]
    prim_stat = stat_df[stat_df["metric_family"] == "primary"]
    report_lines = [
        "# Phase 4.1 Paired Evaluation Report (SKU-Clustered)",
        "",
        "- **Holdout Period:** `2018-06-23` to `2018-08-24` (63 continuous days × 53 SKUs × 3 seeds = 159 paired episodes/policy; aggregated to **n = 53 SKU-level paired means**)",
        "- **Statistical Method:** Paired SKU-cluster bootstrap (10,000 replicates, seed=42) + Wilcoxon signed-rank test ($n=53$) + Holm–Bonferroni correction",
        "",
        "## Deterministic Lead-Time Holdout Summary (n = 53 SKU Clusters)",
        det_comp[["policy", "unit_fill_rate_pct_mean", "cycle_service_level_pct_mean", "stockouts_per_month_mean", "inventory_turnover_mean", "monthly_holding_cost_mean", "total_inventory_cost_mean", "total_reward_mean"]].to_markdown(index=False),
        "",
        "## Primary Metric Paired Statistical Tests (Holm-Adjusted, n = 53)",
        prim_stat[["comparison", "metric", "mean_diff", "boot_ci95_low", "boot_ci95_high", "wilcoxon_pvalue_raw", "wilcoxon_pvalue_holm", "cohens_dz", "significant_holm_p05"]].to_markdown(index=False),
    ]
    REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")

    print("\n=== Deterministic Lead-Time Summary (n=53 SKU Clusters) ===")
    print(det_comp[["policy", "unit_fill_rate_pct_mean", "stockouts_per_month_mean", "inventory_turnover_mean", "monthly_holding_cost_mean", "total_inventory_cost_mean", "total_reward_mean"]].to_string(index=False))
    print(f"\nGenerated {len(figs)} figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
