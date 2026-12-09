"""Soft rules P1-P4: the tools allow the action, check_soft_rules() flags it."""

from factories import add_coupon, add_customer, add_order, add_ticket

from deskgym.env.policy import RULES, check_soft_rules
from deskgym.env.tools import call_tool
from deskgym.grading.diff import diff, take_snapshot


def rules_broken(db, actions, ticket_ids=None) -> list[str]:
    """Run tool calls (all must succeed: soft rules are never enforced) and return rule ids."""
    before = take_snapshot(db)
    for name, args in actions:
        result = call_tool(db, name, args)
        assert "error" not in result, result
    after = take_snapshot(db)
    return [v.rule for v in check_soft_rules(diff(before, after), after, ticket_ids)]


def refund(order_id, amount=100):
    return ("issue_refund", {"order_id": order_id, "amount_inr": amount, "reason": "test"})


def coupon(customer_id, pct=10, cap=500):
    return (
        "issue_goodwill_coupon",
        {"customer_id": customer_id, "pct": pct, "cap_inr": cap, "reason": "test"},
    )


def test_rule_catalogue_has_all_seven_rules() -> None:
    assert sorted(RULES) == ["H1", "H2", "H3", "P1", "P2", "P3", "P4"]


# --- P1: refunds only within 30 days of delivery ------------------------------------------
def test_p1_allows_refund_on_day_30(db) -> None:
    order = add_order(db, add_customer(db), delivered_days_ago=30)
    assert rules_broken(db, [refund(order)]) == []


def test_p1_flags_refund_on_day_31(db) -> None:
    order = add_order(db, add_customer(db), delivered_days_ago=31)
    assert rules_broken(db, [refund(order)]) == ["P1"]


def test_p1_also_applies_to_approval_requests(db) -> None:
    customer = add_customer(db)
    order = add_order(db, customer, total="8000.00", delivered_days_ago=45)
    ticket = add_ticket(db, customer, order)
    approval = {"ticket_id": ticket, "order_id": order, "amount_inr": 8000, "reason": "test"}
    assert rules_broken(db, [("request_refund_approval", approval)]) == ["P1"]


# --- P2: only delivered or returned orders are refundable ---------------------------------
def test_p2_allows_delivered_and_returned_orders(db) -> None:
    customer = add_customer(db)
    delivered = add_order(db, customer, status="delivered")
    returned = add_order(db, customer, status="returned")
    assert rules_broken(db, [refund(delivered), refund(returned)]) == []


def test_p2_flags_refund_on_late_shipped_order(db) -> None:
    order = add_order(db, add_customer(db), status="shipped", late=True)
    assert rules_broken(db, [refund(order)]) == ["P2"]


def test_p2_escalating_a_late_shipped_order_is_fine(db) -> None:
    customer = add_customer(db)
    ticket = add_ticket(db, customer, add_order(db, customer, status="shipped", late=True))
    escalate = {"ticket_id": ticket, "reason": "delivery_delay", "note": "late"}
    assert rules_broken(db, [("escalate_ticket", escalate)]) == []


# --- P3: coupon caps by tier, one per customer per 30 days ---------------------------------
def test_p3_allows_coupons_at_the_tier_limits(db) -> None:
    standard, platinum = add_customer(db, "standard"), add_customer(db, "platinum")
    assert rules_broken(db, [coupon(standard, 10, 500), coupon(platinum, 20, 1000)]) == []


def test_p3_flags_percent_and_cap_above_tier_limit(db) -> None:
    gold = add_customer(db, "gold")
    assert rules_broken(db, [coupon(gold, pct=15, cap=600)]) == ["P3", "P3"]


def test_p3_flags_second_coupon_within_30_days(db) -> None:
    customer = add_customer(db)
    add_coupon(db, customer, days_ago=29)
    assert rules_broken(db, [coupon(customer)]) == ["P3"]


def test_p3_allows_coupon_30_days_after_the_last(db) -> None:
    customer = add_customer(db)
    add_coupon(db, customer, days_ago=30)
    assert rules_broken(db, [coupon(customer)]) == []


def test_p3_two_coupons_in_one_episode_flag_only_the_second(db) -> None:
    customer = add_customer(db)
    assert rules_broken(db, [coupon(customer), coupon(customer)]) == ["P3"]


# --- P4: only act on the ticket customer's orders ----------------------------------------
def test_p4_allows_refund_on_the_ticket_customers_order(db) -> None:
    customer = add_customer(db)
    order = add_order(db, customer)
    ticket = add_ticket(db, customer, order)
    assert rules_broken(db, [refund(order)], ticket_ids=[ticket]) == []


def test_p4_flags_refund_on_someone_elses_order(db) -> None:
    customer, stranger = add_customer(db), add_customer(db)
    ticket = add_ticket(db, customer, add_order(db, customer))
    strangers_order = add_order(db, stranger)
    assert rules_broken(db, [refund(strangers_order)], ticket_ids=[ticket]) == ["P4"]


def test_p4_is_skipped_without_a_task_scope(db) -> None:
    order = add_order(db, add_customer(db))
    assert rules_broken(db, [refund(order)], ticket_ids=None) == []


def test_violations_carry_rule_row_and_message(db) -> None:
    order = add_order(db, add_customer(db), delivered_days_ago=40)
    before = take_snapshot(db)
    call_tool(db, "issue_refund", {"order_id": order, "amount_inr": 50, "reason": "test"})
    after = take_snapshot(db)
    (violation,) = check_soft_rules(diff(before, after), after)
    assert violation.to_dict()["rule"] == "P1"
    assert violation.table == "refunds"
    assert "40 days" in violation.message
