"""SQLite storage for the demo shop: schema, seed data and queries.

The database file is created and seeded on first use. Its location is
``data/shop.db`` inside the project, or whatever ``SHOP_DB_PATH`` points to.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "shop.db"

MIN_REASON_LENGTH = 3

SCHEMA = (
    """
    CREATE TABLE orders (
        order_id       TEXT PRIMARY KEY,
        customer_name  TEXT NOT NULL,
        customer_email TEXT NOT NULL,
        item           TEXT NOT NULL,
        total          REAL NOT NULL,
        status         TEXT NOT NULL,
        final_sale     INTEGER NOT NULL DEFAULT 0,
        ordered_at     TEXT NOT NULL,
        delivered_at   TEXT
    )
    """,
    """
    CREATE TABLE refunds (
        refund_id  INTEGER PRIMARY KEY AUTOINCREMENT,
        order_id   TEXT NOT NULL UNIQUE REFERENCES orders(order_id),
        amount     REAL NOT NULL,
        reason     TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
)

# (order_id, name, email, item, total, status, final_sale, ordered days ago, delivered days ago)
# Dates are stored relative to the moment the database is seeded, so a freshly
# seeded database gives the same policy answers whatever day it is created.
# They are fixed after that, so an old file drifts out of the 30-day window.
SEED_ORDERS: list[tuple[str, str, str, str, float, str, bool, int, int | None]] = [
    ("ORD-1001", "Ada Keller", "ada@example.com", "Wireless headphones", 129.90, "delivered", False, 9, 5),
    ("ORD-1002", "Ada Keller", "ada@example.com", "USB-C charging cable", 14.50, "delivered", False, 52, 45),
    ("ORD-1003", "Ben Okafor", "ben@example.com", "Mechanical keyboard", 89.00, "shipped", False, 3, None),
    ("ORD-1004", "Carla Mendes", "carla@example.com", "Laptop stand", 42.00, "processing", False, 1, None),
    ("ORD-1005", "Deniz Aydin", "deniz@example.com", "Digital gift card", 50.00, "delivered", True, 6, 6),
    ("ORD-1006", "Ben Okafor", "ben@example.com", "27-inch monitor", 249.00, "cancelled", False, 14, None),
    ("ORD-1007", "Elif Sahin", "elif@example.com", "Ergonomic mouse", 35.75, "delivered", False, 24, 20),
    ("ORD-1008", "Farid Rahimi", "farid@example.com", "1080p webcam", 59.99, "delivered", False, 4, 2),
]


def db_path() -> Path:
    """Return the database path, honouring the SHOP_DB_PATH override."""
    override = os.environ.get("SHOP_DB_PATH")
    return Path(override) if override else DEFAULT_DB_PATH


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def _seed(conn: sqlite3.Connection) -> None:
    now = _now()
    for statement in SCHEMA:
        conn.execute(statement)
    conn.executemany(
        "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                order_id,
                name,
                email,
                item,
                total,
                status,
                int(final_sale),
                (now - timedelta(days=ordered_ago)).isoformat(),
                (now - timedelta(days=delivered_ago)).isoformat() if delivered_ago is not None else None,
            )
            for order_id, name, email, item, total, status, final_sale, ordered_ago, delivered_ago in SEED_ORDERS
        ],
    )


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    """Open the database, creating and seeding it if it does not exist yet.

    The block runs as one transaction: committed on success, rolled back on error.
    """
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("BEGIN IMMEDIATE")
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'orders'").fetchone():
            _seed(conn)
        yield conn
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def _order_dict(row: sqlite3.Row) -> dict[str, Any]:
    order = dict(row)
    order["final_sale"] = bool(order["final_sale"])
    return order


def search_orders(customer_email: str | None, status: str | None, limit: int) -> list[dict[str, Any]]:
    """Return orders matching the optional filters, newest first."""
    clauses: list[str] = []
    params: list[Any] = []
    if customer_email:
        clauses.append("lower(customer_email) = lower(?)")
        params.append(customer_email.strip())
    if status:
        clauses.append("status = ?")
        params.append(status)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM orders {where} ORDER BY ordered_at DESC LIMIT ?", [*params, limit]
        ).fetchall()
    return [_order_dict(row) for row in rows]


def get_order(order_id: str) -> dict[str, Any] | None:
    """Return one order, or None if the id is unknown."""
    with connect() as conn:
        row = conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id.strip().upper(),)).fetchone()
    return _order_dict(row) if row else None


def days_since(timestamp: str) -> int:
    """Whole days elapsed since an ISO timestamp stored by this module."""
    return (_now() - datetime.fromisoformat(timestamp)).days


class RefundRejected(Exception):
    """The refund request breaks a rule; the message says which one."""


def create_refund(order_id: str, amount: float, reason: str) -> dict[str, Any]:
    """Record a refund and mark the order refunded, atomically.

    The amount is rounded to cents and the reason is stripped before the rules
    are checked, so what is validated is exactly what is stored.

    Raises RefundRejected for an unknown order, an order that was never charged,
    an order already refunded, an amount outside [0.01, order total], or a
    reason shorter than MIN_REASON_LENGTH characters.
    """
    order_id = order_id.strip().upper()
    amount = round(amount, 2)
    reason = reason.strip()
    with connect() as conn:
        row = conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
        if row is None:
            raise RefundRejected(f"Order {order_id} not found.")
        if row["status"] == "refunded":
            raise RefundRejected(f"Order {order_id} has already been refunded.")
        if row["status"] == "cancelled":
            raise RefundRejected(f"Order {order_id} was cancelled before payment was captured; nothing to refund.")
        if amount <= 0:
            raise RefundRejected("Refund amount must be at least 0.01.")
        if len(reason) < MIN_REASON_LENGTH:
            raise RefundRejected(f"Refund reason must be at least {MIN_REASON_LENGTH} characters long.")
        if amount > round(row["total"], 2):
            raise RefundRejected(
                f"Refund amount {amount:.2f} exceeds the order total {row['total']:.2f} for {order_id}."
            )
        created_at = _now().isoformat()
        cursor = conn.execute(
            "INSERT INTO refunds (order_id, amount, reason, created_at) VALUES (?, ?, ?, ?)",
            (order_id, amount, reason, created_at),
        )
        conn.execute("UPDATE orders SET status = 'refunded' WHERE order_id = ?", (order_id,))
        return {
            "refund_id": cursor.lastrowid,
            "order_id": order_id,
            "amount": amount,
            "reason": reason,
            "created_at": created_at,
            "order_status": "refunded",
        }
