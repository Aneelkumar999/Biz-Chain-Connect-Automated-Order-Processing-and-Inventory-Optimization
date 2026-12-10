"""Automated unit and integration tests for Phase 5 live PO pipeline & 8D API."""
from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from src import db
from src.api import app
from src.inventory_service import leadtime_ddqn_reorder_decision
from src.purchase_order_service import (
    calculate_inventory_position,
    calculate_transit_buckets,
    cancel_purchase_order,
    create_purchase_order,
    get_purchase_order,
    list_purchase_orders,
    process_due_deliveries,
    receive_purchase_order,
)


@pytest.fixture()
def isolated_db(tmp_path, monkeypatch):
    """Provide a fresh isolated SQLite DB with legacy purchase_orders + seeded SKUs."""
    db_path = tmp_path / "test_phase5.db"
    test_engine = create_engine(f"sqlite:///{db_path.as_posix()}", echo=False)

    with test_engine.begin() as conn:
        conn.execute(
            text(
                """CREATE TABLE inventory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT,
                    sku TEXT,
                    warehouse TEXT,
                    on_hand INTEGER,
                    reserved INTEGER
                );"""
            )
        )
        # Create legacy Phase 0 purchase_orders table to test non-destructive migration
        conn.execute(
            text(
                """CREATE TABLE purchase_orders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sku TEXT,
                    qty INTEGER,
                    created_at TEXT,
                    status TEXT
                );"""
            )
        )
        conn.execute(
            text(
                """CREATE TABLE sales (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT,
                    sku TEXT,
                    qty INTEGER,
                    price REAL,
                    promo_flag INTEGER,
                    channel TEXT,
                    order_id TEXT
                );"""
            )
        )
        conn.execute(
            text(
                "INSERT INTO inventory (date, sku, warehouse, on_hand, reserved) "
                "VALUES ('2018-08-24', 'alimentos', 'WH1', 40, 0), "
                "('2018-08-24', 'bebes', 'WH1', 25, 0), "
                "('2018-08-24', 'beleza_saude', 'WH1', 30, 0)"
            )
        )

    db.migrate_purchase_orders_table(target_engine=test_engine)
    monkeypatch.setattr(db, "engine", test_engine)
    return test_engine


def test_1_migration_preserves_table_and_adds_columns(isolated_db):
    with isolated_db.connect() as conn:
        cols = {r[1] for r in conn.execute(text("PRAGMA table_info(purchase_orders)")).fetchall()}
    for required in ("order_id", "expected_delivery_at", "received_at", "lead_time_days", "idempotency_key"):
        assert required in cols


def test_2_3_4_18_po_creation_validation_and_idempotency(isolated_db):
    with pytest.raises(ValueError, match="Unknown SKU"):
        create_purchase_order("INVALID_SKU", 10)
    with pytest.raises(ValueError, match="positive integer"):
        create_purchase_order("alimentos", 0)
    with pytest.raises(ValueError, match="positive integer"):
        create_purchase_order("alimentos", -5)

    po1 = create_purchase_order("alimentos", 20, lead_time_days=7, created_at="2026-01-01", idempotency_key="key-1")
    assert po1["status"] == "in_transit"
    assert po1["expected_delivery_at"] == "2026-01-08"
    assert po1["idempotent_replay"] is False

    # Duplicate submission with same idempotency_key returns existing PO without duplicating
    po_dup = create_purchase_order("alimentos", 20, lead_time_days=7, created_at="2026-01-01", idempotency_key="key-1")
    assert po_dup["order_id"] == po1["order_id"]
    assert po_dup["idempotent_replay"] is True
    assert len(list_purchase_orders(sku="alimentos")) == 1


def test_6_7_8_9_21_transit_buckets_boundaries_and_isolation(isolated_db):
    # Create POs at exact boundary lead times relative to 2026-01-01:
    # 1d -> 1-7; 7d -> 1-7; 8d -> 8-14; 14d -> 8-14; 15d -> 15+
    po_1 = create_purchase_order("alimentos", 10, lead_time_days=1, created_at="2026-01-01")
    po_7 = create_purchase_order("alimentos", 15, lead_time_days=7, created_at="2026-01-01")
    po_8 = create_purchase_order("alimentos", 20, lead_time_days=8, created_at="2026-01-01")
    po_14 = create_purchase_order("alimentos", 25, lead_time_days=14, created_at="2026-01-01")
    po_15 = create_purchase_order("alimentos", 30, lead_time_days=15, created_at="2026-01-01")
    # Different SKU must stay isolated
    create_purchase_order("bebes", 50, lead_time_days=5, created_at="2026-01-01")

    tb = calculate_transit_buckets("alimentos", as_of_date="2026-01-01")
    assert tb["in_transit_1_7"] == 25   # 10 + 15
    assert tb["in_transit_8_14"] == 45  # 20 + 25
    assert tb["in_transit_15_plus"] == 30
    assert tb["outstanding_order_qty"] == 100

    # Cancel po_8 -> excluded immediately
    cancel_purchase_order(po_8["order_id"])
    tb_after_cancel = calculate_transit_buckets("alimentos", as_of_date="2026-01-01")
    assert tb_after_cancel["in_transit_8_14"] == 25
    assert tb_after_cancel["outstanding_order_qty"] == 80

    # Receive po_1 on 2026-01-02 -> excluded from transit buckets & added to inventory once
    rec = receive_purchase_order(po_1["order_id"], received_at="2026-01-02")
    assert rec["status"] == "received"
    assert rec["new_on_hand"] == 50  # 40 + 10
    tb_after_rec = calculate_transit_buckets("alimentos", as_of_date="2026-01-02")
    assert tb_after_rec["in_transit_1_7"] == 15


def test_5_12_13_14_15_capacity_and_atomic_receipt_guards(isolated_db):
    # alimentos has 40 on_hand -> capacity remaining = 160
    with pytest.raises(ValueError, match="exceeds inventory capacity"):
        create_purchase_order("alimentos", 170, lead_time_days=7, created_at="2026-01-01")

    po = create_purchase_order("alimentos", 30, lead_time_days=7, created_at="2026-01-01")
    pos = calculate_inventory_position("alimentos")
    assert pos["inventory_position"] == 70
    assert pos["available_capacity"] == 130

    # Early receipt blocked unless force_early=True
    with pytest.raises(ValueError, match="not due until"):
        receive_purchase_order(po["order_id"], received_at="2026-01-05")

    rec = receive_purchase_order(po["order_id"], received_at="2026-01-08")
    assert rec["new_on_hand"] == 70
    # Repeated receipt blocked
    with pytest.raises(ValueError, match="already been received"):
        receive_purchase_order(po["order_id"], received_at="2026-01-08")
    # Cancelling received PO blocked
    with pytest.raises(ValueError, match="already received"):
        cancel_purchase_order(po["order_id"])


def test_10_11_16_17_19_20_22_api_end_to_end_and_8d_state(isolated_db):
    with TestClient(app) as client:
        # 16. Preview GET /reorder has zero DB side effects
        r0 = client.get("/reorder/bebes?policy=DDQN_LEADTIME&as_of_date=2026-01-01")
        assert r0.status_code == 200
        d0 = r0.json()
        assert d0["decision_source"] == "Lead-Time Double DQN"
        assert d0["outstanding_order_qty"] == 0
        assert len(d0["state_8d"]) == 8
        assert all(np.isfinite(d0["state_8d"]))
        assert client.get("/purchase-orders?sku=bebes").json() == []

        # 17. Explicit PO creation via API (bebes LT=10d, start inv=25)
        po_resp = client.post(
            "/purchase-orders",
            json={
                "sku": "bebes",
                "qty": 30,
                "created_at": "2026-01-01",
                "idempotency_key": "demo-po-1",
                "policy_source": "DDQN_LEADTIME",
            },
        )
        assert po_resp.status_code == 200
        po_data = po_resp.json()
        assert po_data["expected_delivery_at"] == "2026-01-11"

        # 18. Idempotent API replay
        po_replay = client.post(
            "/purchase-orders",
            json={"sku": "bebes", "qty": 30, "created_at": "2026-01-01", "idempotency_key": "demo-po-1"},
        ).json()
        assert po_replay["order_id"] == po_data["order_id"]
        assert po_replay["idempotent_replay"] is True

        # Reorder preview reflects 30u in 8-14d bucket (remaining = 10d on 2026-01-01)
        r1 = client.get("/reorder/bebes?policy=DDQN_LEADTIME&as_of_date=2026-01-01").json()
        assert r1["outstanding_order_qty"] == 30
        assert r1["in_transit_8_14"] == 30
        assert r1["inventory_position"] == 55  # 25 + 30
        assert np.isclose(r1["state_8d"][4], 30.0 / 200.0)

        # 22. Process due deliveries on 2026-01-11 -> receives PO exactly once
        proc = client.post("/purchase-orders/process-deliveries", json={"as_of_date": "2026-01-11", "sku": "bebes"}).json()
        assert proc["received_count"] == 1
        r2 = client.get("/reorder/bebes?policy=DDQN_LEADTIME&as_of_date=2026-01-11").json()
        assert r2["on_hand"] == 55
        assert r2["outstanding_order_qty"] == 0
        assert r2["in_transit_8_14"] == 0

    # 20. Incompatible/missing 8D checkpoint never silently switches to 4D baseline
    fb = leadtime_ddqn_reorder_decision(
        sku="bebes",
        available=25.0,
        forecast=6.5,
        lead_time_days=10,
        checkpoint_path="models/ddqn_baseline_v2.pt",
        allow_fallback=True,
    )
    assert fb["decision_source"] == "Rule-Based Fallback"
    assert fb["fallback_used"] is True


def test_phase5_1_capacity_lifecycle_and_concurrency(isolated_db):
    from concurrent.futures import ThreadPoolExecutor
    from src.purchase_order_service import CapacityExceededError, IdempotencyConflictError

    # Set alimentos to 150 on_hand
    with isolated_db.begin() as conn:
        conn.execute(
            text("INSERT INTO inventory (date, sku, warehouse, on_hand, reserved) VALUES ('2026-01-01', 'alimentos', 'WH1', 150, 0)")
        )

    # Case 1 & 2: 150 + 30 OK; 150 + 60 fails; 150 + 30 + 30 fails
    po30 = create_purchase_order("alimentos", 30, lead_time_days=7, created_at="2026-01-01", idempotency_key="cap-1")
    assert po30["qty"] == 30
    with pytest.raises(CapacityExceededError):
        create_purchase_order("alimentos", 60, lead_time_days=7, created_at="2026-01-01", idempotency_key="cap-2")
    with pytest.raises(CapacityExceededError):
        create_purchase_order("alimentos", 30, lead_time_days=7, created_at="2026-01-01", idempotency_key="cap-3")

    # Idempotency conflict when reusing key with different qty
    with pytest.raises(IdempotencyConflictError):
        create_purchase_order("alimentos", 10, lead_time_days=7, created_at="2026-01-01", idempotency_key="cap-1")

    # Case 4 & 9: inventory rises to 180 before delivery -> receipt rolls back without truncating
    with isolated_db.begin() as conn:
        conn.execute(
            text("INSERT INTO inventory (date, sku, warehouse, on_hand, reserved) VALUES ('2026-01-05', 'alimentos', 'WH1', 180, 0)")
        )
    with pytest.raises(CapacityExceededError):
        receive_purchase_order(po30["order_id"], received_at="2026-01-08")
    assert get_purchase_order(po30["order_id"])["status"] == "in_transit"
    assert db.inventory_rows_by_sku(target_engine=isolated_db)["alimentos"]["on_hand"] == 180

    # Concurrent capacity test on bebes (start=25, cap=175 -> two threads ordering 100 each)
    def try_order(idx: int):
        return create_purchase_order("bebes", 100, lead_time_days=10, created_at="2026-01-01", idempotency_key=f"conc-{idx}")

    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(try_order, 1), pool.submit(try_order, 2)]
        outcomes = []
        for f in futs:
            try:
                outcomes.append(("ok", f.result()))
            except CapacityExceededError:
                outcomes.append(("cap_err", None))
    assert sum(1 for k, _ in outcomes if k == "ok") == 1
    assert sum(1 for k, _ in outcomes if k == "cap_err") == 1


def test_phase5_1_zero_day_boundary_and_idempotent_migration(isolated_db):
    # Legacy row inserted before second migration run
    with isolated_db.begin() as conn:
        conn.execute(
            text("INSERT INTO purchase_orders (sku, qty, created_at, status) VALUES ('alimentos', 5, '2025-12-01', 'received')")
        )
    # Re-running migration must be safe and preserve legacy row
    db.migrate_purchase_orders_table(target_engine=isolated_db)
    with isolated_db.connect() as conn:
        cnt = conn.execute(text("SELECT COUNT(*) FROM purchase_orders")).scalar()
    assert cnt == 1

    # 0-day remaining lead time must go to due_for_delivery_qty, NOT in_transit_1_7
    create_purchase_order("bebes", 20, lead_time_days=5, created_at="2026-01-01")
    tb_due = calculate_transit_buckets("bebes", as_of_date="2026-01-06")
    assert tb_due["due_for_delivery_qty"] == 20
    assert tb_due["in_transit_1_7"] == 0
    assert tb_due["outstanding_order_qty"] == 20


def test_phase5_1_api_409_conflict_and_unclamped_ddqn_action(isolated_db):
    with TestClient(app) as client:
        # bebes has 25 on_hand -> available_capacity=175 >= 50 -> exact action*10 match
        r = client.get("/reorder/bebes?policy=DDQN_LEADTIME&as_of_date=2026-01-01").json()
        assert r["available_capacity"] == 175
        assert r["suggested_order_qty"] == r["dqn_action"] * 10

        # Idempotency conflict returns 409
        p1 = client.post("/purchase-orders", json={"sku": "bebes", "qty": 10, "idempotency_key": "api-k1"})
        assert p1.status_code == 200
        p2 = client.post("/purchase-orders", json={"sku": "bebes", "qty": 20, "idempotency_key": "api-k1"})
        assert p2.status_code == 409

