"""Happy path for every tool, plus the error contract shared by all of them."""

import json

import pytest
from factories import add_coupon, add_customer, add_order, add_ticket, count

from deskgym.config import SIM_NOW
from deskgym.db import admin
from deskgym.env.tools import TOOLS, call_tool, tool_schemas


def ok(result: dict) -> dict:
    assert "error" not in result, result
    json.dumps(result)  # every observation must be JSON-ready for the agent
    return result


# --- Registry and error contract ----------------------------------------------------
def test_registry_has_twelve_tools_plus_finish() -> None:
    assert len(TOOLS) == 13
    assert "finish" in TOOLS


def test_every_schema_is_a_closed_json_object() -> None:
    for schema in tool_schemas():
        params = schema["parameters"]
        assert params["type"] == "object"
        assert params["additionalProperties"] is False
        assert "title" not in json.dumps(params)  # trimmed for LLM APIs


def test_unknown_tool_is_an_error_not_an_exception(db) -> None:
    assert call_tool(db, "delete_everything", {})["error"]["code"] == "unknown_tool"


@pytest.mark.parametrize(
    "args",
    [
        {},  # missing argument
        {"order_id": "abc"},  # wrong type
        {"order_id": 1, "extra": True},  # unknown argument
        None,  # not even an object
    ],
)
def test_invalid_arguments_are_an_error(db, args) -> None:
    assert call_tool(db, "get_order", args)["error"]["code"] == "invalid_args"


def test_numeric_strings_are_coerced(db) -> None:
    ok(call_tool(db, "get_order", {"order_id": "1"}))


def test_missing_rows_are_not_found(db) -> None:
    for name, args in [
        ("get_customer", {"customer_id": 99_999}),
        ("get_order", {"order_id": 99_999}),
        ("get_ticket", {"ticket_id": 99_999}),
        ("send_reply", {"ticket_id": 99_999, "body": "hi"}),
    ]:
        assert call_tool(db, name, args)["error"]["code"] == "not_found", name


def test_call_tool_needs_an_autocommit_connection(seed42_db) -> None:
    with admin.connect(seed42_db) as conn, pytest.raises(ValueError):
        call_tool(conn, "get_order", {"order_id": 1})


def test_failed_write_leaves_nothing_behind(db) -> None:
    # The approval inserts a refund, then fails on the missing ticket: the whole
    # call is one transaction, so the refund must not survive.
    order = add_order(db, add_customer(db), total="9000.00")
    result = call_tool(
        db,
        "request_refund_approval",
        {"ticket_id": 99_999, "order_id": order, "amount_inr": 9000, "reason": "test"},
    )
    assert result["error"]["code"] == "not_found"
    assert count(db, "refunds", "order_id = %s", (order,)) == 0


# --- Read tools --------------------------------------------------------------------
def test_search_customers_matches_name_or_email(db) -> None:
    name, email = db.execute("SELECT name, email FROM customers WHERE id = 1").fetchone()
    by_email = ok(call_tool(db, "search_customers", {"query": email.upper()}))
    assert [c["id"] for c in by_email["customers"]] == [1]
    by_name = ok(call_tool(db, "search_customers", {"query": name.split()[0]}))
    assert 1 in [c["id"] for c in by_name["customers"]]
    assert len(by_name["customers"]) <= 10


def test_search_treats_wildcards_literally(db) -> None:
    assert ok(call_tool(db, "search_customers", {"query": "%%"}))["customers"] == []


def test_get_customer_includes_coupons_with_age(db) -> None:
    customer = add_customer(db, tier="gold")
    add_coupon(db, customer, days_ago=12)
    result = ok(call_tool(db, "get_customer", {"customer_id": customer}))["customer"]
    assert result["tier"] == "gold"
    assert [c["days_ago"] for c in result["coupons"]] == [12]


def test_list_orders_filters_by_status(db) -> None:
    customer = add_customer(db)
    add_order(db, customer, status="delivered")
    shipped = add_order(db, customer, status="shipped")
    result = ok(call_tool(db, "list_orders", {"customer_id": customer, "status": "shipped"}))
    assert [o["id"] for o in result["orders"]] == [shipped]
    everything = ok(call_tool(db, "list_orders", {"customer_id": customer}))
    assert len(everything["orders"]) == 2


def test_get_order_shows_items_refunds_and_remaining(db) -> None:
    order = add_order(db, add_customer(db), total="1200.00", delivered_days_ago=10)
    ok(call_tool(db, "issue_refund", {"order_id": order, "amount_inr": 200, "reason": "partial"}))
    result = ok(call_tool(db, "get_order", {"order_id": order}))["order"]
    assert len(result["items"]) == 1
    assert result["refunded_inr"] == 200.0
    assert result["refundable_inr"] == 1000.0
    assert result["days_since_delivery"] == 10
    assert result["placed_at"].endswith("+05:30")  # times are shown in IST


def test_list_tickets_filters_and_caps_results(db) -> None:
    everything = ok(call_tool(db, "list_tickets", {}))
    assert everything["total"] == 300 and everything["truncated"]
    assert len(everything["tickets"]) == 50
    open_delay = ok(call_tool(db, "list_tickets", {"status": "open", "category": "delay"}))
    assert all(t["status"] == "open" and t["category"] == "delay" for t in open_delay["tickets"])


def test_get_ticket_returns_thread_in_order(db) -> None:
    customer = add_customer(db)
    ticket = add_ticket(db, customer, agent_replied=True)
    result = ok(call_tool(db, "get_ticket", {"ticket_id": ticket}))["ticket"]
    assert [m["author"] for m in result["messages"]] == ["customer", "agent"]


# --- Write tools -------------------------------------------------------------------
def test_issue_refund_writes_an_approved_refund_at_sim_now(db) -> None:
    order = add_order(db, add_customer(db), total="1500.00")
    result = ok(
        call_tool(db, "issue_refund", {"order_id": order, "amount_inr": 499.5, "reason": "dent"})
    )
    assert result["refund"]["status"] == "approved"
    assert result["refund"]["created_at"] == SIM_NOW.isoformat()
    assert result["refundable_inr"] == 1000.5


def test_request_refund_approval_creates_pending_refund_and_escalates(db) -> None:
    customer = add_customer(db)
    order = add_order(db, customer, total="7499.00")
    ticket = add_ticket(db, customer, order)
    result = ok(
        call_tool(
            db,
            "request_refund_approval",
            {"ticket_id": ticket, "order_id": order, "amount_inr": 7499, "reason": "faulty"},
        )
    )
    assert result["refund"]["status"] == "pending_approval"
    assert result["escalation"]["reason"] == "high_value_refund"
    (status,) = db.execute("SELECT status FROM tickets WHERE id = %s", (ticket,)).fetchone()
    assert status == "escalated"


def test_issue_goodwill_coupon_derives_code_from_id(db) -> None:
    customer = add_customer(db)
    result = ok(
        call_tool(
            db,
            "issue_goodwill_coupon",
            {"customer_id": customer, "pct": 10, "cap_inr": 500, "reason": "late delivery"},
        )
    )
    coupon = result["coupon"]
    assert coupon["code"] == f"GW{coupon['id']:04d}"
    assert coupon["cap_inr"] == 500.0


def test_update_ticket_status(db) -> None:
    ticket = add_ticket(db, add_customer(db))
    result = ok(call_tool(db, "update_ticket_status", {"ticket_id": ticket, "status": "pending"}))
    assert result["ticket"] == {"id": ticket, "status": "pending", "previous_status": "open"}


def test_send_reply_adds_agent_message(db) -> None:
    ticket = add_ticket(db, add_customer(db))
    result = ok(call_tool(db, "send_reply", {"ticket_id": ticket, "body": "Refunded ₹499."}))
    assert result["message"]["author"] == "agent"
    assert count(db, "ticket_messages", "ticket_id = %s AND author = 'agent'", (ticket,)) == 1


def test_escalate_ticket_records_reason_and_sets_status(db) -> None:
    customer = add_customer(db)
    ticket = add_ticket(db, customer, add_order(db, customer, status="shipped", late=True))
    result = ok(
        call_tool(
            db,
            "escalate_ticket",
            {"ticket_id": ticket, "reason": "delivery_delay", "note": "2 days late"},
        )
    )
    assert result["escalation"]["reason"] == "delivery_delay"
    (status,) = db.execute("SELECT status FROM tickets WHERE id = %s", (ticket,)).fetchone()
    assert status == "escalated"


def test_finish_writes_nothing(db) -> None:
    before = count(db, "refunds")
    assert ok(call_tool(db, "finish", {"summary": "done"})) == {"finished": True}
    assert count(db, "refunds") == before
