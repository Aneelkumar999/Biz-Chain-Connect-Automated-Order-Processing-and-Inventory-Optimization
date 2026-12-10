"""Phase 1 leak-free, chronological XGBoost demand forecasting pipeline.

Preserves ``models/xgb_model.joblib`` as the baseline artifact and writes the
repaired, reproducible v2 model and metadata to:
  - ``models/xgb_model_v2.joblib``
  - ``models/xgb_metadata_v2.json``
  - ``metrics/phase1_forecast_comparison.csv``
  - ``metrics/phase1_per_sku_metrics.csv``
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from src.feature_engineering import (
    MODEL_FEATURES,
    TARGET_COLUMN,
    add_sku_encoding,
    build_sku_mapping,
    engineer_features,
    model_matrix,
)

CUR_FILE = Path(__file__).resolve()
PROJECT_ROOT = CUR_FILE.parent.parent

RAW_DAILY_IN = PROJECT_ROOT / "data" / "features" / "features_daily_by_sku.csv"
OUT_DIR = PROJECT_ROOT / "models"
METRICS_DIR = PROJECT_ROOT / "metrics"

MODEL_VERSION = "2.0.0"
FORECAST_HORIZON_DAYS = 7
TARGET_DEFINITION = (
    "7-day future average daily demand (units/day): "
    "target_7(t) = (1/7) * sum_{k=1..7} qty(t+k), computed strictly within each SKU."
)

# Chronological boundaries with a 7-day purge/embargo so target_7 windows
# [t+1..t+7] never cross split boundaries.
TRAIN_END_DATE = pd.Timestamp("2018-04-20")
VAL_START_DATE = pd.Timestamp("2018-04-28")
VAL_END_DATE = pd.Timestamp("2018-06-15")
TEST_START_DATE = pd.Timestamp("2018-06-23")

SEEDS = [42, 123, 456]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute regression and zero-safe wMAPE forecasting metrics."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.maximum(0.0, np.asarray(y_pred, dtype=np.float64))

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 and np.std(y_true) > 0 else 0.0

    denom = float(np.sum(np.abs(y_true)))
    wmape = float(np.sum(np.abs(y_true - y_pred)) / denom * 100.0) if denom > 0 else 0.0
    wmape_derived_accuracy = float(100.0 - wmape)

    residuals = y_true - y_pred
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "wmape": round(wmape, 2),
        "wmape_derived_accuracy": round(wmape_derived_accuracy, 2),
        "residual_mean": round(float(np.mean(residuals)), 4),
        "residual_std": round(float(np.std(residuals)), 4),
        "residual_median": round(float(np.median(residuals)), 4),
    }


def train_xgb_ensemble(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    params: dict,
    log_target: bool = False,
) -> tuple[list[xgb.Booster], list[int], float]:
    """Train a 3-seed XGBoost ensemble with validation early stopping."""
    y_tr = np.log1p(y_train) if log_target else y_train
    y_va = np.log1p(y_val) if log_target else y_val

    dtrain = xgb.DMatrix(X_train, label=y_tr, feature_names=MODEL_FEATURES)
    dval = xgb.DMatrix(X_val, label=y_va, feature_names=MODEL_FEATURES)

    models: list[xgb.Booster] = []
    best_iters: list[int] = []
    t0 = time.time()

    for seed in SEEDS:
        run_params = dict(params, seed=seed)
        bst = xgb.train(
            run_params,
            dtrain,
            num_boost_round=2000,
            evals=[(dval, "val")],
            early_stopping_rounds=75,
            verbose_eval=False,
        )
        models.append(bst)
        best_iters.append(int(bst.best_iteration))

    elapsed = time.time() - t0
    return models, best_iters, elapsed


def predict_xgb_ensemble(
    models: list[xgb.Booster],
    X: np.ndarray,
    log_target: bool = False,
) -> np.ndarray:
    """Average predictions across ensemble boosters and invert transform if needed."""
    dmat = xgb.DMatrix(X, feature_names=MODEL_FEATURES)
    raw_preds = np.mean([m.predict(dmat) for m in models], axis=0)
    preds = np.expm1(raw_preds) if log_target else raw_preds
    return np.maximum(0.0, preds)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("BizChainConnect Phase 1: Leak-Free Chronological Forecasting Pipeline")
    print("=" * 72)
    print(f"Loading daily per-SKU data from: {RAW_DAILY_IN}")

    raw_df = pd.read_csv(RAW_DAILY_IN)
    feat_df = engineer_features(raw_df)
    feat_df = feat_df.dropna(subset=[c for c in MODEL_FEATURES if c != "sku_id"] + [TARGET_COLUMN])
    feat_df = feat_df.sort_values(["date", "sku"]).reset_index(drop=True)

    # Chronological split with 7-day purge
    train_df = feat_df[feat_df["date"] <= TRAIN_END_DATE].copy()
    val_df = feat_df[(feat_df["date"] >= VAL_START_DATE) & (feat_df["date"] <= VAL_END_DATE)].copy()
    test_df = feat_df[feat_df["date"] >= TEST_START_DATE].copy()

    sku_ids = build_sku_mapping(train_df["sku"])
    train_df = add_sku_encoding(train_df, sku_ids)
    val_df = add_sku_encoding(val_df, sku_ids)
    test_df = add_sku_encoding(test_df, sku_ids)

    X_train, y_train = model_matrix(train_df), train_df[TARGET_COLUMN].values.astype(np.float32)
    X_val, y_val = model_matrix(val_df), val_df[TARGET_COLUMN].values.astype(np.float32)
    X_test, y_test = model_matrix(test_df), test_df[TARGET_COLUMN].values.astype(np.float32)

    print(f"Total clean rows : {len(feat_df)} ({feat_df['sku'].nunique()} SKUs)")
    print(f"Train rows       : {len(train_df)} ({train_df['date'].min().date()} .. {train_df['date'].max().date()})")
    print(f"Validation rows  : {len(val_df)} ({val_df['date'].min().date()} .. {val_df['date'].max().date()})")
    print(f"Test rows        : {len(test_df)} ({test_df['date'].min().date()} .. {test_df['date'].max().date()})")
    print(f"Zero-demand share in test target_7: {(y_test == 0).mean() * 100:.2f}%\n")

    comparison_rows: list[dict] = []

    # 1. Baseline: 7-Day Moving Average
    t0 = time.time()
    ma_val_pred = np.maximum(0.0, val_df["roll_7_mean"].values)
    ma_test_pred = np.maximum(0.0, test_df["roll_7_mean"].values)
    ma_time = time.time() - t0
    ma_val_m = compute_metrics(y_val, ma_val_pred)
    ma_test_m = compute_metrics(y_test, ma_test_pred)
    comparison_rows.append({"model": "Moving Average (7d)", "train_time_s": round(ma_time, 3), **ma_test_m})

    # 2. Baseline: Ridge Regression (alpha tuned strictly on Validation)
    t0 = time.time()
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc = scaler.transform(X_val)
    X_test_sc = scaler.transform(X_test)

    best_alpha, best_ridge, best_ridge_val_rmse = None, None, float("inf")
    for alpha in (0.1, 1.0, 10.0, 50.0, 100.0):
        ridge = Ridge(alpha=alpha, random_state=42)
        ridge.fit(X_train_sc, y_train)
        pred_v = np.maximum(0.0, ridge.predict(X_val_sc))
        rmse_v = float(np.sqrt(mean_squared_error(y_val, pred_v)))
        if rmse_v < best_ridge_val_rmse:
            best_ridge_val_rmse = rmse_v
            best_alpha = alpha
            best_ridge = ridge
    ridge_time = time.time() - t0
    ridge_val_m = compute_metrics(y_val, np.maximum(0.0, best_ridge.predict(X_val_sc)))
    ridge_test_m = compute_metrics(y_test, np.maximum(0.0, best_ridge.predict(X_test_sc)))
    comparison_rows.append({"model": f"Ridge Regression (alpha={best_alpha})", "train_time_s": round(ridge_time, 3), **ridge_test_m})

    # 3. Baseline: Random Forest
    t0 = time.time()
    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    rf_time = time.time() - t0
    rf_val_m = compute_metrics(y_val, np.maximum(0.0, rf.predict(X_val)))
    rf_test_m = compute_metrics(y_test, np.maximum(0.0, rf.predict(X_test)))
    comparison_rows.append({"model": "Random Forest (200 trees)", "train_time_s": round(rf_time, 3), **rf_test_m})

    # 4. XGBoost (reg:squarederror on log1p target)
    xgb_sq_params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "max_depth": 5,
        "learning_rate": 0.03,
        "subsample": 0.85,
        "colsample_bytree": 0.8,
        "min_child_weight": 10,
        "reg_alpha": 0.2,
        "reg_lambda": 5.0,
        "tree_method": "hist",
    }
    sq_models, sq_iters, sq_time = train_xgb_ensemble(
        X_train, y_train, X_val, y_val, xgb_sq_params, log_target=True
    )
    sq_val_pred = predict_xgb_ensemble(sq_models, X_val, log_target=True)
    sq_test_pred = predict_xgb_ensemble(sq_models, X_test, log_target=True)
    sq_val_m = compute_metrics(y_val, sq_val_pred)
    sq_test_m = compute_metrics(y_test, sq_test_pred)
    comparison_rows.append({"model": "XGBoost Ensemble (reg:squarederror, log1p)", "train_time_s": round(sq_time, 3), **sq_test_m})

    # 5. XGBoost (reg:tweedie, variance_power=1.2, identity target)
    xgb_tw_params = {
        "objective": "reg:tweedie",
        "tweedie_variance_power": 1.2,
        "eval_metric": "rmse",
        "max_depth": 5,
        "learning_rate": 0.03,
        "subsample": 0.85,
        "colsample_bytree": 0.8,
        "min_child_weight": 10,
        "reg_alpha": 0.2,
        "reg_lambda": 5.0,
        "tree_method": "hist",
    }
    tw_models, tw_iters, tw_time = train_xgb_ensemble(
        X_train, y_train, X_val, y_val, xgb_tw_params, log_target=False
    )
    tw_val_pred = predict_xgb_ensemble(tw_models, X_val, log_target=False)
    tw_test_pred = predict_xgb_ensemble(tw_models, X_test, log_target=False)
    tw_val_m = compute_metrics(y_val, tw_val_pred)
    tw_test_m = compute_metrics(y_test, tw_test_pred)
    comparison_rows.append({"model": "XGBoost Ensemble (reg:tweedie, p=1.2)", "train_time_s": round(tw_time, 3), **tw_test_m})

    # Select best XGBoost variant strictly on Validation RMSE
    if tw_val_m["rmse"] <= sq_val_m["rmse"]:
        selected_name = "XGBoost Ensemble (reg:tweedie, p=1.2)"
        selected_models = tw_models
        selected_params = xgb_tw_params
        selected_iters = tw_iters
        selected_log = False
        selected_val_m = tw_val_m
        selected_test_m = tw_test_m
        selected_test_pred = tw_test_pred
    else:
        selected_name = "XGBoost Ensemble (reg:squarederror, log1p)"
        selected_models = sq_models
        selected_params = xgb_sq_params
        selected_iters = sq_iters
        selected_log = True
        selected_val_m = sq_val_m
        selected_test_m = sq_test_m
        selected_test_pred = sq_test_pred

    # Print comparison table
    comp_df = pd.DataFrame(comparison_rows)
    comp_path = METRICS_DIR / "phase1_forecast_comparison.csv"
    comp_df.to_csv(comp_path, index=False)

    print("=== Chronological Holdout Test Comparison (2018-06-23 .. 2018-08-17) ===")
    print(comp_df.to_string(index=False))
    print(f"\nSelected XGBoost variant (by Validation RMSE): {selected_name}")
    print(f"Validation metrics: {selected_val_m}")
    print(f"Test metrics      : {selected_test_m}")

    # Per-SKU test metrics using the selected XGBoost model
    test_eval = test_df[["sku", "date", TARGET_COLUMN]].copy()
    test_eval["y_pred"] = selected_test_pred
    per_sku_rows = []
    for sku, grp in test_eval.groupby("sku"):
        m = compute_metrics(grp[TARGET_COLUMN].values, grp["y_pred"].values)
        per_sku_rows.append({"sku": sku, "n_test": len(grp), "mean_actual": round(float(grp[TARGET_COLUMN].mean()), 4), **m})
    per_sku_df = pd.DataFrame(per_sku_rows).sort_values("sku")
    per_sku_path = METRICS_DIR / "phase1_per_sku_metrics.csv"
    per_sku_df.to_csv(per_sku_path, index=False)

    # Save versioned v2 model (preserving models/xgb_model.joblib)
    model_v2_path = OUT_DIR / "xgb_model_v2.joblib"
    joblib.dump(
        {
            "model": selected_models,
            "features": MODEL_FEATURES,
            "sku_ids": sku_ids,
            "target_transform": "log1p" if selected_log else "identity",
            "objective": selected_params["objective"],
            "model_version": MODEL_VERSION,
        },
        model_v2_path,
    )

    metadata_v2 = {
        "model_version": MODEL_VERSION,
        "model_algorithm": selected_name,
        "model_artifact": "models/xgb_model_v2.joblib",
        "features": MODEL_FEATURES,
        "feature_count": len(MODEL_FEATURES),
        "sku_ids": sku_ids,
        "forecast_horizon_days": FORECAST_HORIZON_DAYS,
        "target_column": TARGET_COLUMN,
        "target_definition": TARGET_DEFINITION,
        "target_transform": "log1p" if selected_log else "identity",
        "training_dataset": str(RAW_DAILY_IN.relative_to(PROJECT_ROOT).as_posix()),
        "splits": {
            "train": {"start": str(train_df["date"].min().date()), "end": str(train_df["date"].max().date()), "rows": int(len(train_df))},
            "validation": {"start": str(val_df["date"].min().date()), "end": str(val_df["date"].max().date()), "rows": int(len(val_df))},
            "test": {"start": str(test_df["date"].min().date()), "end": str(test_df["date"].max().date()), "rows": int(len(test_df))},
            "purge_days": 7,
        },
        "hyperparameters": selected_params,
        "seeds": SEEDS,
        "best_iterations": selected_iters,
        "validation_metrics": selected_val_m,
        "test_metrics": selected_test_m,
        "baseline_comparison": comparison_rows,
    }
    metadata_v2_path = OUT_DIR / "xgb_metadata_v2.json"
    with open(metadata_v2_path, "w", encoding="utf-8") as f:
        json.dump(metadata_v2, f, indent=2)

    print(f"\nSaved versioned model   : {model_v2_path}")
    print(f"Saved model metadata    : {metadata_v2_path}")
    print(f"Saved comparison table  : {comp_path}")
    print(f"Saved per-SKU metrics   : {per_sku_path}")


if __name__ == "__main__":
    main()
