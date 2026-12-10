"""Persistent purchase-order lifecycle, delivery processing, and transit-bucket service."""
from __future__ import annotations

import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
from sqlalchemy import text

from src import db
from src.rl_leadtime_env import load_lead_time_table, load_rl_config

VALID_PO_STATUSES = ("ordered", "in_transit", "received", "cancelled")
OUTSTANDING_STATUSES = ("ordered", "in_transit")
MAX_INVENTORY = int(load_rl_config()["environment"]["max_inventory"])


class IdempotencyConflictError(ValueError):
    """Raised when an idempotency key is reused with a different request payload."""


class CapacityExceededError(ValueError):
    """Raised when creating or receiving a PO would exceed MAX_INVENTORY."""


def _parse_date_str(val: str | None) -> str:
    if val is None:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return pd.to_datetime(val).strftime("%Y-%m-%d")


@contextmanager
def _immediate_tx(eng):
    """Execute a serialized SQLite write transaction (BEGIN IMMEDIATE) with rollback on error."""
    with eng.connect() as conn:
        conn.exec_driver_sql("BEGIN IMMEDIATE")
        try:
            yield conn
            conn.exec_driver_sql("COMMIT")
        except Exception:
            conn.exec_driver_sql("ROLLBACK")
            raise


def _row_to_po(row) -> dict[str, Any]:
    return {
        "id": int(row[0]),
        "order_id": row[1],
        "sku": row[2],
        "qty": int(row[3]),
        "created_at": row[4],
        "expected_delivery_at": row[5],
        "received_at": row[6],
        "lead_time_days": int(row[7]) if row[7] is not None else None,
        "status": row[8],
        "updated_at": row[9],
        "idempotency_key": row[10],
        "policy_source": row[11],
        "notes": row[12],
    }


_PO_SELECT = (
    "SELECT id, order_id, sku, qty, created_at, expected_delivery_at, "
    "received_at, lead_time_days, status, updated_at, idempotency_key, policy_source, notes "
    "FROM purchase_orders"
)


def get_purchase_order(order_id: str, target_engine=None) -> dict[str, Any] | None:
    eng = target_engine or db.engine
    with eng.connect() as conn:
        row = conn.execute(
            text(f"{_PO_SELECT} WHERE order_id = :oid"),
            {"oid": order_id},
        ).fetchone()
    return _row_to_po(row) if row else None


def list_purchase_orders(
    sku: str | None = None,
    status: str | None = None,
    target_engine=None,
) -> list[dict[str, Any]]:
    eng = target_engine or db.engine
    clauses, params = [], {}
    if sku is not None:
        clauses.append("sku = :sku")
        params["sku"] = sku
    if status is not None:
        if status not in VALID_PO_STATUSES:
            raise ValueError(f"Invalid status '{status}'. Must be one of {VALID_PO_STATUSES}")
        clauses.append("status = :status")
        params["status"] = status
    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    with eng.connect() as conn:
        rows = conn.execute(text(f"{_PO_SELECT}{where} ORDER BY id DESC"), params).fetchall()
    return [_row_to_po(r) for r in rows]


def calculate_outstanding_qty(sku: str, target_engine=None) -> int:
    eng = target_engine or db.engine
    with eng.connect() as conn:
        val = conn.execute(
            text(
                "SELECT COALESCE(SUM(qty), 0) FROM purchase_orders "
                "WHERE sku = :sku AND status IN ('ordered', 'in_transit')"
            ),
            {"sku": sku},
        ).scalar()
    return int(val or 0)


def calculate_transit_buckets(
    sku: str,
    as_of_date: str | None = None,
    target_engine=None,
) -> dict[str, int]:
    """Aggregate outstanding PO quantities into due (<=0d) and future (1-7d, 8-14d, 15+d) buckets."""
    eng = target_engine or db.engine
    ref_dt = pd.to_datetime(_parse_date_str(as_of_date)).normalize()

    with eng.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT qty, expected_delivery_at FROM purchase_orders "
                "WHERE sku = :sku AND status IN ('ordered', 'in_transit')"
            ),
            {"sku": sku},
        ).fetchall()

    due_qty = b1_7 = b8_14 = b15_plus = 0
    for qty, exp_str in rows:
        q = int(qty or 0)
        if q <= 0:
            continue
        if exp_str:
            exp_dt = pd.to_datetime(exp_str).normalize()
            rem = int((exp_dt - ref_dt).days)
        else:
            rem = 0

        if rem <= 0:
            due_qty += q
        elif rem <= 7:
            b1_7 += q
        elif rem <= 14:
            b8_14 += q
        else:
            b15_plus += q

    return {
        "due_for_delivery_qty": int(due_qty),
        "in_transit_1_7": int(b1_7),
        "in_transit_8_14": int(b8_14),
        "in_transit_15_plus": int(b15_plus),
        "outstanding_order_qty": int(due_qty + b1_7 + b8_14 + b15_plus),
    }


def calculate_inventory_position(
    sku: str,
    available_inventory: float | None = None,
    target_engine=None,
) -> dict[str, int]:
    eng = target_engine or db.engine
    if available_inventory is None:
        inv = db.inventory_rows_by_sku(target_engine=eng).get(sku, {"on_hand": 0, "reserved": 0})
        avail = max(0, int(inv["on_hand"]) - int(inv["reserved"]))
    else:
        avail = max(0, int(available_inventory))
    outstanding = calculate_outstanding_qty(sku, target_engine=eng)
    inv_pos = avail + outstanding
    capacity_remaining = max(0, MAX_INVENTORY - inv_pos)
    return {
        "available_inventory": avail,
        "outstanding_order_qty": outstanding,
        "inventory_position": inv_pos,
        "available_capacity": capacity_remaining,
    }


def create_purchase_order(
    sku: str,
    qty: int,
    lead_time_days: int | None = None,
    created_at: str | None = None,
    idempotency_key: str | None = None,
    policy_source: str | None = "MANUAL",
    notes: str | None = None,
    status: str = "in_transit",
    target_engine=None,
) -> dict[str, Any]:
    """Validate and atomically persist a simulated internal purchase order."""
    eng = target_engine or db.engine
    lt_table = load_lead_time_table()
    if sku not in lt_table:
        raise ValueError(f"Unknown SKU '{sku}'. Must be one of the 53 catalog SKUs.")

    if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
        raise ValueError(f"Ordered quantity must be a positive integer, got {qty!r}.")

    if status not in OUTSTANDING_STATUSES:
        raise ValueError(f"Initial PO status must be in {OUTSTANDING_STATUSES}, got '{status}'.")

    lt = int(lead_time_days) if lead_time_days is not None else int(lt_table[sku][0])
    if lt < 1:
        raise ValueError(f"lead_time_days must be >= 1, got {lt}.")

    created_date = _parse_date_str(created_at)
    expected_date = (pd.to_datetime(created_date) + timedelta(days=lt)).strftime("%Y-%m-%d")
    now_iso = datetime.now(timezone.utc).isoformat()

    with _immediate_tx(eng) as conn:
        if idempotency_key:
            existing = conn.execute(
                text(f"{_PO_SELECT} WHERE idempotency_key = :ikey"),
                {"ikey": idempotency_key},
            ).fetchone()
            if existing:
                po = _row_to_po(existing)
                if po["sku"] != sku or po["qty"] != qty or po["lead_time_days"] != lt:
                    raise IdempotencyConflictError(
                        f"Idempotency key '{idempotency_key}' already used for "
                        f"sku={po['sku']}, qty={po['qty']}, lead_time_days={po['lead_time_days']}."
                    )
                po["idempotent_replay"] = True
                return po

        inv_row = conn.execute(
            text(
                "SELECT on_hand, reserved FROM inventory "
                "WHERE sku = :sku ORDER BY date DESC, id DESC LIMIT 1"
            ),
            {"sku": sku},
        ).fetchone()
        avail = max(0, int(inv_row[0] or 0) - int(inv_row[1] or 0)) if inv_row else 0
        out_val = conn.execute(
            text(
                "SELECT COALESCE(SUM(qty), 0) FROM purchase_orders "
                "WHERE sku = :sku AND status IN ('ordered', 'in_transit')"
            ),
            {"sku": sku},
        ).scalar()
        inv_pos = avail + int(out_val or 0)
        if inv_pos + qty > MAX_INVENTORY:
            raise CapacityExceededError(
                f"Order exceeds inventory capacity ({MAX_INVENTORY}): "
                f"inventory_position={inv_pos} + qty={qty} > {MAX_INVENTORY}."
            )

        order_id = f"PO-{uuid.uuid4().hex[:10].upper()}"
        conn.execute(
            text(
                "INSERT INTO purchase_orders "
                "(order_id, sku, qty, created_at, expected_delivery_at, received_at, "
                "lead_time_days, status, updated_at, idempotency_key, policy_source, notes) "
                "VALUES (:order_id, :sku, :qty, :created_at, :expected_delivery_at, NULL, "
                ":lead_time_days, :status, :updated_at, :idempotency_key, :policy_source, :notes)"
            ),
            {
                "order_id": order_id,
                "sku": sku,
                "qty": qty,
                "created_at": created_date,
                "expected_delivery_at": expected_date,
                "lead_time_days": lt,
                "status": status,
                "updated_at": now_iso,
                "idempotency_key": idempotency_key,
                "policy_source": policy_source,
                "notes": notes,
            },
        )
        created = conn.execute(
            text(f"{_PO_SELECT} WHERE order_id = :oid"),
            {"oid": order_id},
        ).fetchone()

    po = _row_to_po(created)
    po["idempotent_replay"] = False
    return po


def receive_purchase_order(
    order_id: str,
    received_at: str | None = None,
    force_early: bool = False,
    target_engine=None,
) -> dict[str, Any]:
    """Atomically receive an outstanding PO and increment on_hand inventory once without truncation."""
    eng = target_engine or db.engine
    rec_date = _parse_date_str(received_at)
    now_iso = datetime.now(timezone.utc).isoformat()

    with _immediate_tx(eng) as conn:
        row = conn.execute(
            text(f"{_PO_SELECT} WHERE order_id = :oid"),
            {"oid": order_id},
        ).fetchone()
        if not row:
            raise KeyError(f"Purchase order '{order_id}' not found.")

        po = _row_to_po(row)
        if po["status"] == "received":
            raise ValueError(f"Purchase order '{order_id}' has already been received.")
        if po["status"] == "cancelled":
            raise ValueError(f"Purchase order '{order_id}' was cancelled and cannot be received.")

        if not force_early and po["expected_delivery_at"]:
            if pd.to_datetime(rec_date).normalize() < pd.to_datetime(po["expected_delivery_at"]).normalize():
                raise ValueError(
                    f"Order '{order_id}' is not due until {po['expected_delivery_at']} "
                    f"(current simulated date: {rec_date}). Pass force_early=True to override."
                )

        inv_row = conn.execute(
            text(
                "SELECT on_hand, reserved, warehouse FROM inventory "
                "WHERE sku = :sku ORDER BY date DESC, id DESC LIMIT 1"
            ),
            {"sku": po["sku"]},
        ).fetchone()
        prev_on_hand = int(inv_row[0] or 0) if inv_row else 0
        reserved = int(inv_row[1] or 0) if inv_row else 0
        warehouse = inv_row[2] if (inv_row and inv_row[2]) else "WH1"
        new_on_hand = prev_on_hand + po["qty"]

        if new_on_hand > MAX_INVENTORY:
            raise CapacityExceededError(
                f"Receiving '{order_id}' ({po['qty']}u) would exceed capacity ({MAX_INVENTORY}): "
                f"on_hand={prev_on_hand} + qty={po['qty']} = {new_on_hand}."
            )

        conn.execute(
            text(
                "INSERT INTO inventory (date, sku, warehouse, on_hand, reserved) "
                "VALUES (:date, :sku, :warehouse, :on_hand, :reserved)"
            ),
            {
                "date": rec_date,
                "sku": po["sku"],
                "warehouse": warehouse,
                "on_hand": new_on_hand,
                "reserved": reserved,
            },
        )
        conn.execute(
            text(
                "UPDATE purchase_orders SET status = 'received', received_at = :rec, updated_at = :upd "
                "WHERE order_id = :oid"
            ),
            {"rec": rec_date, "upd": now_iso, "oid": order_id},
        )
        updated = conn.execute(
            text(f"{_PO_SELECT} WHERE order_id = :oid"),
            {"oid": order_id},
        ).fetchone()

    result = _row_to_po(updated)
    result["previous_on_hand"] = prev_on_hand
    result["new_on_hand"] = new_on_hand
    return result


def cancel_purchase_order(order_id: str, target_engine=None) -> dict[str, Any]:
    """Cancel an outstanding purchase order so it no longer counts as in-transit."""
    eng = target_engine or db.engine
    now_iso = datetime.now(timezone.utc).isoformat()
    with _immediate_tx(eng) as conn:
        row = conn.execute(
            text(f"{_PO_SELECT} WHERE order_id = :oid"),
            {"oid": order_id},
        ).fetchone()
        if not row:
            raise KeyError(f"Purchase order '{order_id}' not found.")
        po = _row_to_po(row)
        if po["status"] == "received":
            raise ValueError(f"Purchase order '{order_id}' is already received and cannot be cancelled.")
        if po["status"] == "cancelled":
            raise ValueError(f"Purchase order '{order_id}' is already cancelled.")

        conn.execute(
            text(
                "UPDATE purchase_orders SET status = 'cancelled', updated_at = :upd "
                "WHERE order_id = :oid"
            ),
            {"upd": now_iso, "oid": order_id},
        )
        updated = conn.execute(
            text(f"{_PO_SELECT} WHERE order_id = :oid"),
            {"oid": order_id},
        ).fetchone()
    return _row_to_po(updated)


def process_due_deliveries(
    as_of_date: str | None = None,
    sku: str | None = None,
    target_engine=None,
) -> list[dict[str, Any]]:
    """Receive all outstanding POs whose expected_delivery_at <= as_of_date."""
    eng = target_engine or db.engine
    ref_date = _parse_date_str(as_of_date)
    clauses = ["status IN ('ordered', 'in_transit')", "expected_delivery_at <= :ref_date"]
    params: dict[str, Any] = {"ref_date": ref_date}
    if sku is not None:
        clauses.append("sku = :sku")
        params["sku"] = sku

    with eng.connect() as conn:
        due_rows = conn.execute(
            text(f"SELECT order_id FROM purchase_orders WHERE {' AND '.join(clauses)} ORDER BY id ASC"),
            params,
        ).fetchall()

    received = []
    for (oid,) in due_rows:
        received.append(receive_purchase_order(oid, received_at=ref_date, target_engine=eng))
    return received
