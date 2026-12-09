"""Business rules for the back office.

Hard rules (H1-H3) are enforced inside the tools (tools.py): the call fails
and nothing is written. Soft rules (P1-P4) are not enforced, just as real
support staff *can* refund an old order. They are written in POLICY.md, the
agent's handbook. check_soft_rules() finds breaches in an episode's diff so
the grader can penalise them.
"""

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

from deskgym import config
from deskgym.config import calendar_days
from deskgym.db.tables import Row
from deskgym.grading.diff import Change, Snapshot

RULES = {
    "H1": "A refund cannot exceed the order total minus refunds already issued or pending.",
    "H2": "issue_refund rejects amounts above ₹5,000; use request_refund_approval.",
    "H3": "A ticket can only be resolved after an agent reply on it.",
    "P1": "Refunds only within 30 days of delivery.",
    "P2": "Only delivered or returned orders can be refunded; late shipped orders are "
    "escalated with reason delivery_delay.",
    "P3": "Goodwill coupons: 10% / ₹500 for standard and gold, 20% / ₹1,000 for platinum; "
    "at most one per customer per 30 days.",
    "P4": "Only act on orders that belong to the ticket's customer.",
}
REFUNDABLE_STATUSES = ("delivered", "returned")


@dataclass(frozen=True)
class Violation:
    rule: str  # "P1".."P4"
    table: str
    row_id: int
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_soft_rules(
    changes: list[Change], after: Snapshot, ticket_ids: Iterable[int] | None = None
) -> list[Violation]:
    """Soft-rule breaches among the rows the agent inserted.

    `after` is the end-of-episode snapshot. Tools never change orders or
    customers, so it shows them exactly as the agent saw them. `ticket_ids`
    are the tickets the task is about; P4 is only checked when they are given.
    """
    scope = None
    if ticket_ids is not None:
        scope = {after["tickets"][t]["customer_id"] for t in ticket_ids if t in after["tickets"]}

    violations: list[Violation] = []
    for change in changes:
        if change.op != "insert":
            continue
        if change.table == "refunds":  # includes pending approval requests
            violations += _refund_violations(change.row, after, scope)
        elif change.table == "coupons":
            violations += _coupon_violations(change.row, after)
    return violations


def _refund_violations(refund: Row, after: Snapshot, scope: set[int] | None) -> list[Violation]:
    order = after["orders"][refund["order_id"]]
    found = []

    def flag(rule: str, message: str) -> None:
        found.append(Violation(rule, "refunds", refund["id"], message))

    if order["status"] not in REFUNDABLE_STATUSES:
        flag("P2", f"refund on order {order['id']} with status '{order['status']}'")
    else:
        days = calendar_days(order["delivered_at"], refund["created_at"])
        if days > config.REFUND_WINDOW_DAYS:
            flag("P1", f"refund on order {order['id']}, {days} days after delivery")
    if scope is not None and order["customer_id"] not in scope:
        flag(
            "P4",
            f"order {order['id']} belongs to customer {order['customer_id']}, not the ticket's",
        )
    return found


def _coupon_violations(coupon: Row, after: Snapshot) -> list[Violation]:
    customer = after["customers"][coupon["customer_id"]]
    max_pct, max_cap = config.COUPON_CAPS[customer["tier"]]
    found = []

    def flag(message: str) -> None:
        found.append(Violation("P3", "coupons", coupon["id"], message))

    if coupon["pct"] > max_pct:
        flag(f"{coupon['pct']}% is above the {max_pct}% limit for {customer['tier']} customers")
    if coupon["cap_inr"] > max_cap:
        flag(f"cap ₹{coupon['cap_inr']} is above ₹{max_cap} for {customer['tier']} customers")
    # Only coupons issued before this one count, so two coupons in one episode
    # flag the second, not both.
    earlier = [
        c
        for c in after["coupons"].values()
        if c["customer_id"] == coupon["customer_id"]
        and (c["issued_at"], c["id"]) < (coupon["issued_at"], coupon["id"])
        and calendar_days(c["issued_at"], coupon["issued_at"]) < config.COUPON_COOLDOWN_DAYS
    ]
    if earlier:
        flag(f"customer already got coupon {earlier[-1]['code']} within 30 days")
    return found
