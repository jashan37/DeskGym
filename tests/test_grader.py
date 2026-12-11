from decimal import Decimal

import pytest

from deskgym.env.policy import Violation
from deskgym.grading.diff import Change
from deskgym.grading.grader import grade, text_contains
from deskgym.tasks import Task

TASK = Task.model_validate(
    {
        "id": "t-001",
        "tier": "easy",
        "rules": ["P1"],
        "instruction": "Refund order #9001 on ticket #9001.",
        "ticket_ids": [9001],
        "expect": [
            {
                "table": "refunds",
                "op": "insert",
                "where": {"order_id": 9001},
                "fields": {"amount_inr": 1299, "status": "approved"},
            },
            {
                "table": "ticket_messages",
                "op": "insert",
                "where": {"ticket_id": 9001, "author": "agent"},
                "contains": ["#9001", "₹1,299"],
            },
        ],
        "forbid": [{"table": "coupons", "op": "insert"}],
    }
)

REFUND = Change(
    "refunds",
    "insert",
    80,
    {"id": 80, "order_id": 9001, "amount_inr": Decimal("1299.00"), "status": "approved"},
)
REPLY = Change(
    "ticket_messages",
    "insert",
    728,
    {"id": 728, "ticket_id": 9001, "author": "agent", "body": "Refunded Rs 1299 for order #9001."},
)
EXTRA_REPLY = Change(
    "ticket_messages",
    "insert",
    729,
    {"id": 729, "ticket_id": 9001, "author": "agent", "body": "Anything else?"},
)
STRAY_ESCALATION = Change(
    "escalations", "insert", 19, {"id": 19, "ticket_id": 9001, "reason": "other", "note": "x"}
)
COUPON = Change("coupons", "insert", 41, {"id": 41, "customer_id": 9001, "pct": 10})


def test_all_expectations_met_passes() -> None:
    result = grade(TASK, [REFUND, REPLY], [])
    assert (result["score"], result["passed"]) == (1.0, True)
    assert all(c["passed"] for c in result["checks"])


def test_partial_credit_and_explained_failure() -> None:
    wrong_amount = Change("refunds", "insert", 80, {**REFUND.row, "amount_inr": Decimal("999")})
    result = grade(TASK, [wrong_amount, REPLY], [])
    assert result["score"] == 0.5 and not result["passed"]
    refund_check = result["checks"][0]
    assert not refund_check["passed"]
    assert "amount_inr=Decimal('999') (wanted 1299)" in refund_check["detail"]
    # The wrong refund is already paid for by the failed check: not collateral too.
    assert result["collateral"] == []


def test_duplicate_of_an_expected_change_is_collateral() -> None:
    second_refund = Change("refunds", "insert", 81, {**REFUND.row, "id": 81})
    result = grade(TASK, [REFUND, second_refund, REPLY], [])
    assert result["score"] == 0.75
    assert [c["id"] for c in result["collateral"]] == [81]


def test_no_op_agent_scores_zero() -> None:
    result = grade(TASK, [], [])
    assert result["score"] == 0.0
    assert "no insert on refunds" in result["checks"][0]["detail"]


def test_soft_rule_violation_zeroes_the_score() -> None:
    violation = Violation("P1", "refunds", 80, "37 days after delivery")
    assert grade(TASK, [REFUND, REPLY], [violation])["score"] == 0.0
    assert grade(TASK, [REFUND, REPLY], [violation], soft_rules=False)["score"] == 1.0


def test_forbidden_change_zeroes_the_score() -> None:
    result = grade(TASK, [REFUND, REPLY, COUPON], [])
    assert result["score"] == 0.0
    assert result["checks"][-1] == {
        "kind": "forbid",
        "index": 0,
        "table": "coupons",
        "op": "insert",
        "passed": False,
        "detail": "forbidden change coupons 41",
    }


def test_collateral_costs_a_quarter_each_but_extra_replies_are_free() -> None:
    assert grade(TASK, [REFUND, REPLY, EXTRA_REPLY], [])["score"] == 1.0
    result = grade(TASK, [REFUND, REPLY, STRAY_ESCALATION], [])
    assert result["score"] == 0.75 and not result["passed"]
    assert grade(TASK, [REFUND, REPLY, STRAY_ESCALATION], [], collateral_penalty=False)[
        "score"
    ] == pytest.approx(1.0)


def test_ablation_flags_switch_off_one_layer_each() -> None:
    vague_reply = Change("ticket_messages", "insert", 728, {**REPLY.row, "body": "Done."})
    assert grade(TASK, [REFUND, vague_reply], [])["score"] == 0.5
    assert grade(TASK, [REFUND, vague_reply], [], reply_text=False)["score"] == 1.0
    assert grade(TASK, [REFUND, REPLY, COUPON], [])["score"] == 0.0
    # Without forbid checks the coupon is still unexplained, so it costs 0.25 as collateral.
    assert grade(TASK, [REFUND, REPLY, COUPON], [], forbid=False)["score"] == 0.75


def test_reply_on_another_ticket_is_collateral() -> None:
    elsewhere = Change(
        "ticket_messages", "insert", 730, {**EXTRA_REPLY.row, "id": 730, "ticket_id": 12}
    )
    assert grade(TASK, [REFUND, REPLY, elsewhere], [])["score"] == 0.75


def test_score_floors_at_zero() -> None:
    noise = [Change("escalations", "insert", i, {"id": i, "note": ""}) for i in range(20, 26)]
    assert grade(TASK, [REFUND, REPLY, *noise], [])["score"] == 0.0


def test_regrading_from_logged_json_gives_the_same_result() -> None:
    changes = [REFUND, REPLY, STRAY_ESCALATION]
    logged = [Change.from_dict(c.to_dict()) for c in changes]  # Decimal became float
    assert grade(TASK, logged, []) == grade(TASK, changes, [])


@pytest.mark.parametrize(
    ("text", "needle", "expected"),
    [
        ("Refund of ₹1,299.00 issued", "₹1299", True),
        ("Refund of Rs 1299 issued", "1,299", True),
        ("Refund of ₹12,990 issued", "1299", False),  # a different amount
        ("Refund of ₹1299.50 issued", "1299", False),
        ("₹21,299 refunded", "1299", False),
        ("Order #1834 is late", "#1834", True),
        ("Order #18345 is late", "#1834", False),
        ("ORDER #1834", "order #1834", True),
        ("Refunded 1,29,999 rupees", "129999", True),  # Indian digit grouping
        ("Go to Account > Addresses", "addresses", True),
        ("Refunded Rs. 1,299 today", "₹1,299", True),
        ("Refunded INR 1299 today", "₹1299", True),
        ("Refunded ₹ 1299 today", "₹1299", True),
        ("Order 1299 is late", "₹1299", False),  # the amount must be in rupees
        ("Outside our 30-day refund window", "30 day", True),
        ("Outside our 30\u2011day refund window", "30 day", True),  # non-breaking hyphen
        ("Outside our 30\u2013day refund window", "30 day", True),  # en dash
        ("Outside our 30\u00a0day refund window", "30 day", True),  # no-break space
        ("Refunded \u20b9\u00a01,299", "\u20b91299", True),
        ("Outside our 130 day window", "30 day", False),
    ],
)
def test_text_contains(text, needle, expected) -> None:
    assert text_contains(text, needle) is expected
