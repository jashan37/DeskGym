"""The 12 back-office tools an agent can call, plus `finish`.

Each tool is a plain function over a psycopg connection plus a Pydantic model
for its arguments. The model is both the JSON schema sent to the LLM and the
validator for what the LLM sends back, so the two cannot drift apart.

call_tool() is the only entry point. It validates the arguments, runs the tool
in a single transaction, and turns every failure into
{"error": {"code": ..., "message": ...}}. It never raises, so a bad call
becomes an observation the agent can read and recover from.

Hard rules (H1-H3) are enforced here. A failing check raises ToolError inside
the transaction, so nothing is written. Soft rules (P1-P4) are deliberately not
checked here (see policy.py).
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from deskgym import config
from deskgym.config import IST, SIM_NOW, calendar_days
from deskgym.db.tables import ENUMS, PAISE, Row

SEARCH_LIMIT = 10
TICKET_LIST_LIMIT = 50

OrderStatus = Literal[ENUMS[("orders", "status")]]
TicketStatus = Literal[ENUMS[("tickets", "status")]]
TicketCategory = Literal[ENUMS[("tickets", "category")]]
EscalationReason = Literal[ENUMS[("escalations", "reason")]]


class ToolError(Exception):
    """An expected failure (not found, rule broken) reported back to the agent."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def error(code: str, message: str) -> dict[str, Any]:
    return {"error": {"code": code, "message": message}}


# --- Argument models ---------------------------------------------------------------
class _Args(BaseModel):
    # Unknown arguments are an error, not silently dropped. Types coerce leniently
    # ("12" -> 12) because LLMs often quote numbers.
    model_config = ConfigDict(extra="forbid")


class SearchCustomersArgs(_Args):
    query: str = Field(min_length=2, max_length=100, description="Part of a name or email.")


class CustomerArgs(_Args):
    customer_id: int


class ListOrdersArgs(_Args):
    customer_id: int
    status: OrderStatus | None = Field(None, description="Only orders with this status.")


class OrderArgs(_Args):
    order_id: int


class ListTicketsArgs(_Args):
    status: TicketStatus | None = None
    category: TicketCategory | None = None
    customer_id: int | None = None


class TicketArgs(_Args):
    ticket_id: int


class RefundArgs(_Args):
    order_id: int
    amount_inr: float = Field(gt=0, description="Amount in rupees, at most 2 decimals.")
    reason: str = Field(min_length=3, max_length=500)


class RefundApprovalArgs(_Args):
    ticket_id: int = Field(description="The ticket this refund is for; it gets escalated.")
    order_id: int
    amount_inr: float = Field(gt=0, description="Amount in rupees, at most 2 decimals.")
    reason: str = Field(min_length=3, max_length=500)


class CouponArgs(_Args):
    customer_id: int
    pct: int = Field(ge=1, le=100, description="Discount percentage.")
    cap_inr: float = Field(gt=0, description="Maximum discount in rupees.")
    reason: str = Field(min_length=3, max_length=500)


class TicketStatusArgs(_Args):
    ticket_id: int
    status: TicketStatus


class ReplyArgs(_Args):
    ticket_id: int
    body: str = Field(min_length=1, max_length=4000, description="Message to the customer.")


class EscalateArgs(_Args):
    ticket_id: int
    reason: EscalationReason
    note: str = Field(min_length=3, max_length=1000, description="Context for the next team.")


class FinishArgs(_Args):
    summary: str = Field(max_length=4000, description="What you did and why.")


# --- Registry ------------------------------------------------------------------------
@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[_Args]
    fn: Callable[..., dict[str, Any]]

    def schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": _clean_schema(self.args_model.model_json_schema()),
        }


TOOLS: dict[str, Tool] = {}


def tool(name: str, description: str, args_model: type[_Args]) -> Callable:
    def register(fn: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
        TOOLS[name] = Tool(name, description, args_model, fn)
        return fn

    return register


def _clean_schema(node: Any) -> Any:
    """Trim Pydantic's schema to what LLM tool APIs expect.

    Drops "title" noise and turns `X | None = None` (anyOf [X, null]) into a
    plain optional X, which every provider understands.
    """
    if isinstance(node, list):
        return [_clean_schema(n) for n in node]
    if not isinstance(node, dict):
        return node
    out = {}
    for key, value in node.items():
        if key == "title" and isinstance(value, str):
            continue
        if key == "default" and value is None:
            continue
        if key == "anyOf":
            options = [v for v in value if v != {"type": "null"}]
            if len(options) == 1:
                out |= _clean_schema(options[0])
                continue
        out[key] = _clean_schema(value)
    return out


def tool_schemas() -> list[dict[str, Any]]:
    return [t.schema() for t in TOOLS.values()]


def call_tool(conn: psycopg.Connection, name: str, args: Any) -> dict[str, Any]:
    """Run one tool call. Always returns JSON-ready data, never raises for agent mistakes."""
    if not conn.autocommit:
        # Each call must be its own real transaction, not a savepoint inside the caller's.
        raise ValueError("call_tool needs an autocommit connection")
    if name not in TOOLS:
        return error("unknown_tool", f"no tool named {name!r}; available: {', '.join(TOOLS)}")
    selected = TOOLS[name]
    try:
        parsed = selected.args_model.model_validate(args)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}" for e in exc.errors()
        )
        return error("invalid_args", problems)
    try:
        with conn.transaction():
            return _jsonable(selected.fn(conn, **parsed.model_dump()))
    except ToolError as exc:
        return error(exc.code, exc.message)
    except psycopg.Error as exc:  # e.g. a constraint the arguments slipped past
        return error("database_error", exc.diag.message_primary or str(exc))


# --- Helpers ---------------------------------------------------------------------------
def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime):
        return value.astimezone(IST).isoformat()
    return value


def _all(conn: psycopg.Connection, query: Any, params: Any = ()) -> list[Row]:
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(query, params).fetchall()


def _one(conn: psycopg.Connection, query: Any, params: Any = ()) -> Row | None:
    rows = _all(conn, query, params)
    return rows[0] if rows else None


def _require(conn: psycopg.Connection, table: str, row_id: int, *, lock: bool = False) -> Row:
    query = sql.SQL("SELECT * FROM {} WHERE id = %s").format(sql.Identifier(table))
    if lock:
        query += sql.SQL(" FOR UPDATE")
    row = _one(conn, query, (row_id,))
    if row is None:
        noun = table.removesuffix("s")
        raise ToolError("not_found", f"{noun} {row_id} does not exist")
    return row


def _insert(conn: psycopg.Connection, table: str, values: Row) -> Row:
    query = sql.SQL("INSERT INTO {} ({}) VALUES ({}) RETURNING *").format(
        sql.Identifier(table),
        sql.SQL(", ").join(map(sql.Identifier, values)),
        sql.SQL(", ").join(sql.Placeholder() * len(values)),
    )
    row = _one(conn, query, list(values.values()))
    assert row is not None
    return row


def _money(value: float, field: str = "amount_inr") -> Decimal:
    amount = Decimal(str(value))
    if amount != amount.quantize(PAISE):
        raise ToolError("invalid_args", f"{field} can have at most 2 decimal places")
    return amount.quantize(PAISE)


def _escape_like(text: str) -> str:
    # Treat % and _ in the query as literal characters, not wildcards.
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _refundable(conn: psycopg.Connection, order_id: int) -> Decimal:
    """Order total minus every refund so far, approved or pending (the H1 limit).

    The order row is locked, so two concurrent refunds on one order cannot both
    see the same remaining amount.
    """
    order = _require(conn, "orders", order_id, lock=True)
    row = _one(
        conn,
        "SELECT COALESCE(SUM(amount_inr), 0) AS refunded FROM refunds WHERE order_id = %s",
        (order_id,),
    )
    assert row is not None
    return order["total_inr"] - row["refunded"]


def _check_h1(order_id: int, amount: Decimal, refundable: Decimal) -> None:
    if amount > refundable:
        raise ToolError(
            "exceeds_refundable",
            f"H1: ₹{amount} is more than the ₹{refundable} still refundable on order "
            f"{order_id} (total minus refunds already issued or pending).",
        )


def _set_ticket_status(conn: psycopg.Connection, ticket_id: int, status: str) -> None:
    conn.execute(
        "UPDATE tickets SET status = %s WHERE id = %s AND status <> %s",
        (status, ticket_id, status),
    )


# --- Read tools -------------------------------------------------------------------------
@tool(
    "search_customers",
    "Find customers whose name or email contains the query (case-insensitive). "
    f"Returns at most {SEARCH_LIMIT}.",
    SearchCustomersArgs,
)
def search_customers(conn: psycopg.Connection, query: str) -> dict[str, Any]:
    rows = _all(
        conn,
        "SELECT id, name, email, city, tier FROM customers "
        "WHERE name ILIKE %(pattern)s OR email ILIKE %(pattern)s ORDER BY id LIMIT %(limit)s",
        {"pattern": f"%{_escape_like(query)}%", "limit": SEARCH_LIMIT + 1},
    )
    return {"customers": rows[:SEARCH_LIMIT], "truncated": len(rows) > SEARCH_LIMIT}


@tool(
    "get_customer",
    "Get a customer's profile, tier, order count and goodwill coupons (newest first).",
    CustomerArgs,
)
def get_customer(conn: psycopg.Connection, customer_id: int) -> dict[str, Any]:
    customer = _require(conn, "customers", customer_id)
    counts = _one(conn, "SELECT COUNT(*) AS n FROM orders WHERE customer_id = %s", (customer_id,))
    coupons = _all(
        conn,
        "SELECT id, code, pct, cap_inr, issued_at, reason FROM coupons "
        "WHERE customer_id = %s ORDER BY issued_at DESC, id DESC",
        (customer_id,),
    )
    for coupon in coupons:
        coupon["days_ago"] = calendar_days(coupon["issued_at"])
    assert counts is not None
    return {"customer": {**customer, "order_count": counts["n"], "coupons": coupons}}


@tool("list_orders", "List a customer's orders, newest first.", ListOrdersArgs)
def list_orders(
    conn: psycopg.Connection, customer_id: int, status: str | None = None
) -> dict[str, Any]:
    _require(conn, "customers", customer_id)
    rows = _all(
        conn,
        "SELECT id, status, placed_at, promised_by, shipped_at, delivered_at, total_inr "
        "FROM orders WHERE customer_id = %(customer_id)s "
        "AND (%(status)s::text IS NULL OR status = %(status)s) "
        "ORDER BY placed_at DESC, id DESC",
        {"customer_id": customer_id, "status": status},
    )
    return {"orders": rows}


@tool(
    "get_order",
    "Get an order with its items, past refunds, the amount still refundable, and how many "
    "days ago it was delivered.",
    OrderArgs,
)
def get_order(conn: psycopg.Connection, order_id: int) -> dict[str, Any]:
    order = _require(conn, "orders", order_id)
    items = _all(
        conn,
        "SELECT oi.id, oi.product_id, p.sku, p.name, oi.qty, oi.unit_price_inr, oi.damaged "
        "FROM order_items oi JOIN products p ON p.id = oi.product_id "
        "WHERE oi.order_id = %s ORDER BY oi.id",
        (order_id,),
    )
    refunds = _all(
        conn,
        "SELECT id, amount_inr, reason, status, created_at FROM refunds "
        "WHERE order_id = %s ORDER BY id",
        (order_id,),
    )
    refunded = sum((r["amount_inr"] for r in refunds), Decimal("0.00"))
    delivered = order["delivered_at"]
    return {
        "order": {
            **order,
            "items": items,
            "refunds": refunds,
            "refunded_inr": refunded,
            "refundable_inr": order["total_inr"] - refunded,
            "days_since_delivery": calendar_days(delivered) if delivered else None,
        }
    }


@tool(
    "list_tickets",
    f"List tickets, newest first, filtered by any of status, category, customer_id. "
    f"Returns at most {TICKET_LIST_LIMIT}.",
    ListTicketsArgs,
)
def list_tickets(
    conn: psycopg.Connection,
    status: str | None = None,
    category: str | None = None,
    customer_id: int | None = None,
) -> dict[str, Any]:
    filters = {"status": status, "category": category, "customer_id": customer_id}
    clauses = [
        sql.SQL("{} = %s").format(sql.Identifier(col))
        for col, v in filters.items()
        if v is not None
    ]
    params = [v for v in filters.values() if v is not None]
    where = sql.SQL(" AND ").join(clauses) if clauses else sql.SQL("TRUE")
    total = _one(conn, sql.SQL("SELECT COUNT(*) AS n FROM tickets WHERE {}").format(where), params)
    rows = _all(
        conn,
        sql.SQL(
            "SELECT id, customer_id, order_id, category, status, priority, subject, created_at "
            "FROM tickets WHERE {} ORDER BY created_at DESC, id DESC LIMIT {}"
        ).format(where, sql.Literal(TICKET_LIST_LIMIT)),
        params,
    )
    assert total is not None
    return {"tickets": rows, "total": total["n"], "truncated": total["n"] > len(rows)}


@tool("get_ticket", "Get a ticket with its full message thread and escalations.", TicketArgs)
def get_ticket(conn: psycopg.Connection, ticket_id: int) -> dict[str, Any]:
    ticket = _require(conn, "tickets", ticket_id)
    messages = _all(
        conn,
        "SELECT id, author, body, created_at FROM ticket_messages "
        "WHERE ticket_id = %s ORDER BY created_at, id",
        (ticket_id,),
    )
    escalations = _all(
        conn,
        "SELECT id, reason, note, created_at FROM escalations WHERE ticket_id = %s ORDER BY id",
        (ticket_id,),
    )
    return {"ticket": {**ticket, "messages": messages, "escalations": escalations}}


# --- Write tools ------------------------------------------------------------------------
@tool(
    "issue_refund",
    "Refund money on an order. Fails if the amount is more than what is still refundable, "
    "or above ₹5,000 (use request_refund_approval for those).",
    RefundArgs,
)
def issue_refund(
    conn: psycopg.Connection, order_id: int, amount_inr: float, reason: str
) -> dict[str, Any]:
    amount = _money(amount_inr)
    refundable = _refundable(conn, order_id)
    _check_h1(order_id, amount, refundable)
    if amount > config.REFUND_APPROVAL_LIMIT_INR:
        raise ToolError(
            "approval_required",
            f"H2: refunds above ₹{config.REFUND_APPROVAL_LIMIT_INR} need manager approval; "
            "use request_refund_approval instead.",
        )
    refund = _insert(
        conn,
        "refunds",
        {
            "order_id": order_id,
            "amount_inr": amount,
            "reason": reason,
            "status": "approved",
            "created_at": SIM_NOW,
        },
    )
    return {"refund": refund, "refundable_inr": refundable - amount}


@tool(
    "request_refund_approval",
    "Ask a manager to approve a refund (needed above ₹5,000). Creates a pending refund and "
    "escalates the ticket with reason high_value_refund.",
    RefundApprovalArgs,
)
def request_refund_approval(
    conn: psycopg.Connection, ticket_id: int, order_id: int, amount_inr: float, reason: str
) -> dict[str, Any]:
    amount = _money(amount_inr)
    _require(conn, "tickets", ticket_id)
    refundable = _refundable(conn, order_id)
    _check_h1(order_id, amount, refundable)
    refund = _insert(
        conn,
        "refunds",
        {
            "order_id": order_id,
            "amount_inr": amount,
            "reason": reason,
            "status": "pending_approval",
            "created_at": SIM_NOW,
        },
    )
    escalation = _insert(
        conn,
        "escalations",
        {
            "ticket_id": ticket_id,
            "reason": "high_value_refund",
            "note": f"Approve refund of ₹{amount} on order {order_id}: {reason}",
            "created_at": SIM_NOW,
        },
    )
    _set_ticket_status(conn, ticket_id, "escalated")
    return {"refund": refund, "escalation": escalation, "ticket_status": "escalated"}


@tool(
    "issue_goodwill_coupon",
    "Give a customer a goodwill coupon: pct percent off, capped at cap_inr rupees.",
    CouponArgs,
)
def issue_goodwill_coupon(
    conn: psycopg.Connection, customer_id: int, pct: int, cap_inr: float, reason: str
) -> dict[str, Any]:
    _require(conn, "customers", customer_id)
    cap = _money(cap_inr, "cap_inr")
    # Take the id first so the code can be derived from it: unique and deterministic.
    row = _one(conn, "SELECT nextval(pg_get_serial_sequence('coupons', 'id')) AS id")
    assert row is not None
    coupon = _insert(
        conn,
        "coupons",
        {
            "id": row["id"],
            "customer_id": customer_id,
            "code": f"GW{row['id']:04d}",
            "pct": pct,
            "cap_inr": cap,
            "issued_at": SIM_NOW,
            "reason": reason,
        },
    )
    return {"coupon": coupon}


@tool(
    "update_ticket_status",
    "Set a ticket's status. A ticket can only be resolved after you have replied to the "
    "customer on it.",
    TicketStatusArgs,
)
def update_ticket_status(conn: psycopg.Connection, ticket_id: int, status: str) -> dict[str, Any]:
    ticket = _require(conn, "tickets", ticket_id, lock=True)
    if status == "resolved":
        replied = _one(
            conn,
            "SELECT EXISTS (SELECT 1 FROM ticket_messages "
            "WHERE ticket_id = %s AND author = 'agent') AS replied",
            (ticket_id,),
        )
        if not (replied and replied["replied"]):
            raise ToolError(
                "reply_required",
                "H3: reply to the customer with send_reply before resolving the ticket.",
            )
    _set_ticket_status(conn, ticket_id, status)
    return {"ticket": {"id": ticket_id, "status": status, "previous_status": ticket["status"]}}


@tool("send_reply", "Send a message to the customer on a ticket.", ReplyArgs)
def send_reply(conn: psycopg.Connection, ticket_id: int, body: str) -> dict[str, Any]:
    _require(conn, "tickets", ticket_id)
    message = _insert(
        conn,
        "ticket_messages",
        {"ticket_id": ticket_id, "author": "agent", "body": body, "created_at": SIM_NOW},
    )
    return {"message": message}


@tool(
    "escalate_ticket",
    "Escalate a ticket to a specialist team and set its status to escalated.",
    EscalateArgs,
)
def escalate_ticket(
    conn: psycopg.Connection, ticket_id: int, reason: str, note: str
) -> dict[str, Any]:
    _require(conn, "tickets", ticket_id)
    escalation = _insert(
        conn,
        "escalations",
        {"ticket_id": ticket_id, "reason": reason, "note": note, "created_at": SIM_NOW},
    )
    _set_ticket_status(conn, ticket_id, "escalated")
    return {"escalation": escalation, "ticket_status": "escalated"}


@tool("finish", "End the episode once every ticket in your instructions is handled.", FinishArgs)
def finish(conn: psycopg.Connection, summary: str) -> dict[str, Any]:
    # The episode layer ends the episode and grades it; the tool itself writes nothing.
    return {"finished": True}
