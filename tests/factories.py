"""Insert small, explicit scenarios into a test database.

A rule test reads better when it spells out its scenario ("a delivered order
of ₹7,499, delivered 31 days ago") than when it hunts the generated data for
a row that happens to match.
"""

import uuid
from datetime import timedelta
from decimal import Decimal

import psycopg

from deskgym.config import SIM_NOW

DAY = timedelta(days=1)


def add_customer(conn: psycopg.Connection, tier: str = "standard") -> int:
    (cid,) = conn.execute(
        "INSERT INTO customers (name, email, city, tier, created_at) "
        "VALUES ('Test Customer', %s, 'Pune', %s, %s) RETURNING id",
        (f"test.{uuid.uuid4().hex[:8]}@example.com", tier, SIM_NOW - 400 * DAY),
    ).fetchone()
    return cid


def add_order(
    conn: psycopg.Connection,
    customer_id: int,
    *,
    total: str = "1000.00",
    status: str = "delivered",
    delivered_days_ago: float = 5,
    late: bool = False,
) -> int:
    """One-item order. `late` only matters for shipped orders (promise already passed)."""
    delivered = shipped = None
    if status in ("delivered", "returned"):
        delivered = SIM_NOW - delivered_days_ago * DAY
        shipped = delivered - 2 * DAY
        placed = shipped - DAY
        promised = placed + 5 * DAY
    elif status == "shipped":
        placed = SIM_NOW - 8 * DAY
        shipped = placed + DAY
        promised = SIM_NOW - 2 * DAY if late else SIM_NOW + 2 * DAY
    else:  # placed or cancelled
        placed = SIM_NOW - DAY
        promised = SIM_NOW + 4 * DAY
    (oid,) = conn.execute(
        "INSERT INTO orders (customer_id, status, placed_at, promised_by, shipped_at, "
        "delivered_at, total_inr) VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id",
        (customer_id, status, placed, promised, shipped, delivered, Decimal(total)),
    ).fetchone()
    conn.execute(
        "INSERT INTO order_items (order_id, product_id, qty, unit_price_inr) VALUES (%s, 1, 1, %s)",
        (oid, Decimal(total)),
    )
    return oid


def add_ticket(
    conn: psycopg.Connection,
    customer_id: int,
    order_id: int | None = None,
    *,
    category: str = "refund",
    status: str = "open",
    agent_replied: bool = False,
) -> int:
    created = SIM_NOW - DAY
    (tid,) = conn.execute(
        "INSERT INTO tickets (customer_id, order_id, category, status, priority, subject, body, "
        "created_at) VALUES (%s, %s, %s, %s, 'normal', 'Test', 'Please help', %s) RETURNING id",
        (customer_id, order_id, category, status, created),
    ).fetchone()
    conn.execute(
        "INSERT INTO ticket_messages (ticket_id, author, body, created_at) "
        "VALUES (%s, 'customer', 'Please help', %s)",
        (tid, created),
    )
    if agent_replied:
        conn.execute(
            "INSERT INTO ticket_messages (ticket_id, author, body, created_at) "
            "VALUES (%s, 'agent', 'Looking into it', %s)",
            (tid, created + timedelta(hours=1)),
        )
    return tid


def add_coupon(conn: psycopg.Connection, customer_id: int, *, days_ago: float, pct: int = 5) -> int:
    (coupon_id,) = conn.execute(
        "INSERT INTO coupons (customer_id, code, pct, cap_inr, issued_at, reason) "
        "VALUES (%s, %s, %s, 100, %s, 'test') RETURNING id",
        (customer_id, f"T{uuid.uuid4().hex[:8]}", pct, SIM_NOW - days_ago * DAY),
    ).fetchone()
    return coupon_id


def count(conn: psycopg.Connection, table: str, where: str = "TRUE", params: tuple = ()) -> int:
    (n,) = conn.execute(f"SELECT COUNT(*) FROM {table} WHERE {where}", params).fetchone()
    return n
