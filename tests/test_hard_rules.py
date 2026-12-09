"""Hard rules H1-H3: the tool refuses, returns an error, and writes nothing."""

from factories import add_customer, add_order, add_ticket, count

from deskgym.env.tools import call_tool


def refund(db, order_id, amount):
    return call_tool(
        db, "issue_refund", {"order_id": order_id, "amount_inr": amount, "reason": "test"}
    )


# --- H1: refund <= order total minus refunds already made -------------------------------
def test_h1_allows_refunding_exactly_what_remains(db) -> None:
    order = add_order(db, add_customer(db), total="3000.00")
    assert "error" not in refund(db, order, 1000)
    assert refund(db, order, 2000)["refundable_inr"] == 0.0


def test_h1_blocks_refund_above_what_remains(db) -> None:
    order = add_order(db, add_customer(db), total="3000.00")
    refund(db, order, 2500)
    result = refund(db, order, 600)
    assert result["error"]["code"] == "exceeds_refundable"
    assert "500" in result["error"]["message"]  # tells the agent what is left
    assert count(db, "refunds", "order_id = %s", (order,)) == 1


def test_h1_counts_pending_approvals_as_already_refunded(db) -> None:
    customer = add_customer(db)
    order = add_order(db, customer, total="9000.00")
    ticket = add_ticket(db, customer, order)
    approval = {"ticket_id": ticket, "order_id": order, "amount_inr": 8000, "reason": "test"}
    assert "error" not in call_tool(db, "request_refund_approval", approval)
    assert refund(db, order, 1500)["error"]["code"] == "exceeds_refundable"


def test_h1_also_limits_approval_requests(db) -> None:
    customer = add_customer(db)
    order = add_order(db, customer, total="6000.00")
    ticket = add_ticket(db, customer, order)
    result = call_tool(
        db,
        "request_refund_approval",
        {"ticket_id": ticket, "order_id": order, "amount_inr": 6000.01, "reason": "test"},
    )
    assert result["error"]["code"] == "exceeds_refundable"
    assert count(db, "escalations", "ticket_id = %s", (ticket,)) == 0


# --- H2: issue_refund rejects amounts above INR 5,000 --------------------------------------
def test_h2_allows_exactly_five_thousand(db) -> None:
    order = add_order(db, add_customer(db), total="8000.00")
    assert refund(db, order, 5000)["refund"]["status"] == "approved"


def test_h2_blocks_above_five_thousand_and_points_to_approval(db) -> None:
    order = add_order(db, add_customer(db), total="8000.00")
    result = refund(db, order, 5000.01)
    assert result["error"]["code"] == "approval_required"
    assert "request_refund_approval" in result["error"]["message"]
    assert count(db, "refunds", "order_id = %s", (order,)) == 0


def test_h2_high_value_refund_goes_through_approval(db) -> None:
    customer = add_customer(db)
    order = add_order(db, customer, total="7499.00")
    ticket = add_ticket(db, customer, order)
    result = call_tool(
        db,
        "request_refund_approval",
        {"ticket_id": ticket, "order_id": order, "amount_inr": 7499, "reason": "faulty"},
    )
    assert result["refund"]["status"] == "pending_approval"


# --- H3: resolving needs at least one agent message -------------------------------------------
def test_h3_allows_resolving_after_a_reply(db) -> None:
    ticket = add_ticket(db, add_customer(db))
    call_tool(db, "send_reply", {"ticket_id": ticket, "body": "Done, refund issued."})
    result = call_tool(db, "update_ticket_status", {"ticket_id": ticket, "status": "resolved"})
    assert result["ticket"]["status"] == "resolved"


def test_h3_blocks_resolving_without_a_reply(db) -> None:
    ticket = add_ticket(db, add_customer(db))
    result = call_tool(db, "update_ticket_status", {"ticket_id": ticket, "status": "resolved"})
    assert result["error"]["code"] == "reply_required"
    (status,) = db.execute("SELECT status FROM tickets WHERE id = %s", (ticket,)).fetchone()
    assert status == "open"


def test_h3_only_counts_agent_messages(db) -> None:
    # The customer's own message is not a reply.
    ticket = add_ticket(db, add_customer(db))
    assert count(db, "ticket_messages", "ticket_id = %s", (ticket,)) == 1
    result = call_tool(db, "update_ticket_status", {"ticket_id": ticket, "status": "resolved"})
    assert result["error"]["code"] == "reply_required"


# --- Money format -------------------------------------------------------------------------
def test_amounts_with_more_than_two_decimals_are_rejected(db) -> None:
    order = add_order(db, add_customer(db), total="1000.00")
    assert refund(db, order, 10.005)["error"]["code"] == "invalid_args"
    assert refund(db, order, -5)["error"]["code"] == "invalid_args"
