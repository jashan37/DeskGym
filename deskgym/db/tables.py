"""Table names, enum values and foreign keys shared by the generator, validator and tools.

schema.sql is the source of truth. tests/test_schema.py reads the CHECK
constraints back from Postgres and fails if these Python copies drift.
"""

from decimal import ROUND_HALF_UP, Decimal
from typing import Any

Row = dict[str, Any]
Dataset = dict[str, list[Row]]  # table name -> rows

# Parents before children, so foreign keys resolve while loading.
TABLES = (
    "customers",
    "products",
    "orders",
    "order_items",
    "tickets",
    "ticket_messages",
    "refunds",
    "coupons",
    "escalations",
    "tool_calls",
)

ENUMS: dict[tuple[str, str], tuple[str, ...]] = {
    ("customers", "tier"): ("standard", "gold", "platinum"),
    ("orders", "status"): ("placed", "shipped", "delivered", "cancelled", "returned"),
    ("tickets", "category"): ("refund", "delay", "damaged", "wrong_item", "account", "other"),
    ("tickets", "status"): ("open", "pending", "escalated", "resolved", "closed"),
    ("tickets", "priority"): ("low", "normal", "high"),
    ("ticket_messages", "author"): ("customer", "agent", "system"),
    ("refunds", "status"): ("approved", "pending_approval"),
    ("escalations", "reason"): ("delivery_delay", "high_value_refund", "other"),
}

# (child table, column, parent table)
FOREIGN_KEYS: tuple[tuple[str, str, str], ...] = (
    ("orders", "customer_id", "customers"),
    ("order_items", "order_id", "orders"),
    ("order_items", "product_id", "products"),
    ("tickets", "customer_id", "customers"),
    ("tickets", "order_id", "orders"),
    ("ticket_messages", "ticket_id", "tickets"),
    ("refunds", "order_id", "orders"),
    ("coupons", "customer_id", "customers"),
    ("escalations", "ticket_id", "tickets"),
)

# Columns recording something that already happened, so they must be <= SIM_NOW.
# orders.promised_by is left out: a promise date can be in the future.
EVENT_TIMESTAMPS: dict[str, tuple[str, ...]] = {
    "customers": ("created_at",),
    "orders": ("placed_at", "shipped_at", "delivered_at"),
    "tickets": ("created_at",),
    "ticket_messages": ("created_at",),
    "refunds": ("created_at",),
    "coupons": ("issued_at",),
    "escalations": ("created_at",),
    "tool_calls": ("created_at",),
}

PAISE = Decimal("0.01")


def inr(value: Any) -> Decimal:
    """Money as a Decimal rounded to paise. Binary floats never reach a money column."""
    return Decimal(str(value)).quantize(PAISE, rounding=ROUND_HALF_UP)
