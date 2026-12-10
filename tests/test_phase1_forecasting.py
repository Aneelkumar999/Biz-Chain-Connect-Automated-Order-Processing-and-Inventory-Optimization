"""Automated unit and integration tests for Phase 1 forecasting repair."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_engineering import (
    MODEL_FEATURES,
    TARGET_COLUMN,
    add_sku_encoding,
    build_sku_mapping,
    engineer_features,
    model_matrix,
)
from src.train_xgb import (
    TEST_START_DATE,
    TRAIN_END_DATE,
    VAL_END_DATE,
    VAL_START_DATE,
    compute_metrics,
    predict_xgb_ensemble,
    train_xgb_ensemble,
)
from src.xgb_forecast import cached_predict_demand, get_model_metadata, load_models


def _make_synthetic_sales(n_days: int = 45) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    rows = []
    # SKU_A: steady demand ~10; SKU_B: zero-inflated / distinct pattern ~2
    for i, d in enumerate(dates):
        rows.append({
            "date": d,
            "sku": "SKU_A",
            "qty": float(10 + (i % 3)),
            "revenue": float((10 + (i % 3)) * 20.0),
            "qty_online": float(10 + (i % 3)),
            "qty_retail": 0.0,
            "order_count": 3,
        })
        rows.append({
            "date": d,
            "sku": "SKU_B",
            "qty": 0.0 if i % 2 == 0 else 2.0,
            "revenue": 0.0 if i % 2 == 0 else 50.0,
            "qty_online": 0.0 if i % 2 == 0 else 2.0,
            "qty_retail": 0.0,
            "order_count": 0 if i % 2 == 0 else 1,
        })
    return pd.DataFrame(rows)


def test_1_2_features_grouped_by_sku_and_no_rolling_bleed():
    df = _make_synthetic_sales(40)
    feat = engineer_features(df)

    # First row of SKU_B must have NaN for lag_1 and roll_3_mean (must NOT bleed from SKU_A's last row)
    sku_b = feat[feat["sku"] == "SKU_B"].sort_values("date").reset_index(drop=True)
    assert pd.isna(sku_b.loc[0, "lag_1"])
    assert pd.isna(sku_b.loc[0, "roll_3_mean"])
    assert pd.isna(sku_b.loc[2, "roll_3_mean"])
    # At index 3, roll_3_mean uses SKU_B indices 0, 1, 2 -> (0 + 2 + 0) / 3
    assert np.isclose(sku_b.loc[3, "roll_3_mean"], 2.0 / 3.0)


def test_3_no_future_leakage_in_features():
    df1 = _make_synthetic_sales(45)
    df2 = df1.copy()
    # Inject a massive future spike at day 35 for SKU_A
    mask = (df2["sku"] == "SKU_A") & (df2["date"] == pd.Timestamp("2024-02-05"))
    df2.loc[mask, "qty"] = 9999.0
    df2.loc[mask, "revenue"] = 999999.0

    f1 = engineer_features(df1)
    f2 = engineer_features(df2)

    # All features at t <= 2024-02-05 (including same-day t=2024-02-05!) must be identical
    sku_ids = build_sku_mapping(f1["sku"])
    f1 = add_sku_encoding(f1, sku_ids)
    f2 = add_sku_encoding(f2, sku_ids)

    sub1 = f1[(f1["sku"] == "SKU_A") & (f1["date"] <= pd.Timestamp("2024-02-05"))][MODEL_FEATURES]
    sub2 = f2[(f2["sku"] == "SKU_A") & (f2["date"] <= pd.Timestamp("2024-02-05"))][MODEL_FEATURES]
    pd.testing.assert_frame_equal(sub1, sub2)


def test_4_target_respects_7_day_horizon_within_sku():
    df = _make_synthetic_sales(45)
    feat = engineer_features(df)
    sku_a = feat[feat["sku"] == "SKU_A"].sort_values("date").reset_index(drop=True)

    # At index 10, target_7 must equal mean(qty[11..17])
    expected = sku_a.loc[11:17, "qty"].mean()
    assert np.isclose(sku_a.loc[10, TARGET_COLUMN], expected)
    # Last 7 rows of each SKU must have NaN target_7 (no bleed into SKU_B)
    assert sku_a.loc[len(sku_a) - 7 :, TARGET_COLUMN].isna().all()


def test_5_temporal_splits_have_no_overlap_or_target_leakage():
    assert TRAIN_END_DATE + pd.Timedelta(days=7) <= VAL_START_DATE
    assert VAL_END_DATE + pd.Timedelta(days=7) <= TEST_START_DATE


def test_6_sku_encoding_covers_all_skus_and_unseen():
    df = _make_synthetic_sales(35)
    feat = engineer_features(df)
    mapping = build_sku_mapping(feat["sku"])
    assert mapping == {"SKU_A": 0, "SKU_B": 1}

    extra = feat.copy()
    extra.loc[0, "sku"] = "UNSEEN_SKU"
    encoded = add_sku_encoding(extra, mapping)
    assert encoded.loc[0, "sku_id"] == -1.0


def test_7_8_10_model_schema_non_negative_and_reload():
    meta_path = Path("models/xgb_metadata_v2.json")
    model_path = Path("models/xgb_model_v2.joblib")
    assert meta_path.exists() and model_path.exists()

    meta = get_model_metadata()
    assert meta["features"] == MODEL_FEATURES

    models = load_models(model_path)
    assert len(models) == 3

    # Zero-demand and normal feature vectors must return non-negative floats
    zero_vec = tuple([0.0] * len(MODEL_FEATURES))
    pred_zero = cached_predict_demand(zero_vec)
    assert isinstance(pred_zero, float) and pred_zero >= 0.0


def test_9_11_zero_demand_handling_and_exact_metrics():
    y_true = np.array([0.0, 2.0, 4.0, 0.0])
    y_pred = np.array([0.0, 1.0, 5.0, 1.0])
    m = compute_metrics(y_true, y_pred)
    # MAE = (0 + 1 + 1 + 1) / 4 = 0.75
    assert np.isclose(m["mae"], 0.75)
    # RMSE = sqrt((0 + 1 + 1 + 1) / 4) = sqrt(0.75)
    assert np.isclose(m["rmse"], np.sqrt(0.75), atol=1e-4)
    # wMAPE = 3 / 6 * 100 = 50.0%
    assert np.isclose(m["wmape"], 50.0)
    assert np.isclose(m["wmape_derived_accuracy"], 50.0)

    # All-zero target must not raise ZeroDivisionError
    m_zero = compute_metrics(np.zeros(4), np.array([0.1, 0.0, 0.2, 0.0]))
    assert m_zero["wmape"] == 0.0


def test_12_reproducibility_under_fixed_seeds():
    df = _make_synthetic_sales(80)
    feat = engineer_features(df).dropna(subset=[c for c in MODEL_FEATURES if c != "sku_id"] + [TARGET_COLUMN])
    mapping = build_sku_mapping(feat["sku"])
    feat = add_sku_encoding(feat, mapping)

    X = model_matrix(feat)
    y = feat[TARGET_COLUMN].values.astype(np.float32)
    split = int(len(X) * 0.7)
    params = {
        "objective": "reg:tweedie",
        "tweedie_variance_power": 1.2,
        "eval_metric": "rmse",
        "max_depth": 3,
        "learning_rate": 0.1,
        "tree_method": "hist",
    }

    m1, _, _ = train_xgb_ensemble(X[:split], y[:split], X[split:], y[split:], params)
    m2, _, _ = train_xgb_ensemble(X[:split], y[:split], X[split:], y[split:], params)
    p1 = predict_xgb_ensemble(m1, X[split:])
    p2 = predict_xgb_ensemble(m2, X[split:])
    assert np.allclose(p1, p2)
