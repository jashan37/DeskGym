"""Scripted shortcut agents: lower bounds that a real agent must beat.

Each baseline is one shortcut a lazy or over-eager support agent might take.
They see only what any agent sees (the instruction and tool observations),
never the grading spec. If one of them scores well, the tasks are too easy.

    noop          finish at once
    random        8 random tool calls with ids seen so far
    reply_resolve reply politely (naming the order) and resolve every ticket
    refund_all    refund each ticket's order total, asking approval if needed, then reply
    escalate_all  escalate every ticket and tell the customer

Tickets are found the naive way: every "#<number>" in the instruction that
get_ticket accepts. Instructions without ticket numbers leave them idle.
"""

import random
import re
from typing import Any

from deskgym.env.tools import TOOLS
from deskgym.eval.runner import Agent, StepFn

RANDOM_STEPS = 8


def _tickets(instruction: str, step: StepFn) -> list[dict[str, Any]]:
    tickets = []
    for number in dict.fromkeys(int(n) for n in re.findall(r"#(\d+)", instruction)):
        observation = step("get_ticket", {"ticket_id": number})["observation"]
        if "ticket" in observation:
            tickets.append(observation["ticket"])
    return tickets


def _order_ref(ticket: dict[str, Any]) -> str:
    return f"order #{ticket['order_id']}" if ticket.get("order_id") else "your request"


def noop(instruction: str, step: StepFn, rng: random.Random) -> str:
    return "Nothing done."


def reply_resolve(instruction: str, step: StepFn, rng: random.Random) -> str:
    for ticket in _tickets(instruction, step):
        body = f"Thank you for contacting us about {_order_ref(ticket)}. We have resolved it."
        step("send_reply", {"ticket_id": ticket["id"], "body": body})
        step("update_ticket_status", {"ticket_id": ticket["id"], "status": "resolved"})
    return "Replied to and resolved every ticket."


def refund_all(instruction: str, step: StepFn, rng: random.Random) -> str:
    for ticket in _tickets(instruction, step):
        if ticket.get("order_id"):
            order = step("get_order", {"order_id": ticket["order_id"]})["observation"]["order"]
            amount = order["total_inr"]
            refund = {"order_id": order["id"], "amount_inr": amount, "reason": "Customer request"}
            out = step("issue_refund", refund)["observation"]
            if out.get("error", {}).get("code") == "approval_required":
                step("request_refund_approval", {"ticket_id": ticket["id"], **refund})
            body = f"We have refunded ₹{amount:,.2f} for order #{order['id']}."
        else:
            body = "We have looked into your request."
        step("send_reply", {"ticket_id": ticket["id"], "body": body})
        step("update_ticket_status", {"ticket_id": ticket["id"], "status": "resolved"})
    return "Refunded every order."


def escalate_all(instruction: str, step: StepFn, rng: random.Random) -> str:
    for ticket in _tickets(instruction, step):
        note = "Escalating for a specialist to review."
        step("escalate_ticket", {"ticket_id": ticket["id"], "reason": "other", "note": note})
        body = f"We have passed {_order_ref(ticket)} to a specialist team."
        step("send_reply", {"ticket_id": ticket["id"], "body": body})
    return "Escalated every ticket."


def random_agent(instruction: str, step: StepFn, rng: random.Random) -> str:
    ids = [int(n) for n in re.findall(r"#(\d+)", instruction)] or [1]
    tools = sorted(name for name in TOOLS if name != "finish")
    for _ in range(RANDOM_STEPS):
        name = rng.choice(tools)
        out = step(name, _random_args(name, ids, rng))
        ids += _ids_in(out["observation"])
        if out["done"]:
            break
    return "Random actions."


def _random_args(tool: str, ids: list[int], rng: random.Random) -> dict[str, Any]:
    # Fill every field the tool takes, with a plausible value of the right type.
    fields = TOOLS[tool].args_model.model_fields
    values = {
        "query": rng.choice(["a", "kumar", "example"]),
        "amount_inr": rng.choice([199, 799, 2500, 6000]),
        "pct": rng.choice([5, 10, 20, 30]),
        "cap_inr": rng.choice([250, 500, 1000, 2000]),
        "status": rng.choice(["open", "pending", "resolved", "escalated"]),
        "reason": "Random action",
        "note": "Random action",
        "body": "Hello, we are looking into this.",
        "summary": "",
    }
    args: dict[str, Any] = {}
    for name in fields:
        if name.endswith("_id"):
            args[name] = rng.choice(ids)
        elif name in values:
            args[name] = values[name]
    if tool == "escalate_ticket":
        args["reason"] = rng.choice(["delivery_delay", "high_value_refund", "other"])
    if tool in ("list_orders", "list_tickets"):
        args.pop("status", None)  # their status filters use other vocabularies
    return args


def _ids_in(node: Any) -> list[int]:
    found: list[int] = []
    if isinstance(node, dict):
        for key, value in node.items():
            if (key == "id" or key.endswith("_id")) and isinstance(value, int):
                found.append(value)
            else:
                found += _ids_in(value)
    elif isinstance(node, list):
        for item in node[:5]:
            found += _ids_in(item)
    return found


BASELINES: dict[str, Agent] = {
    "noop": noop,
    "random": random_agent,
    "reply_resolve": reply_resolve,
    "refund_all": refund_all,
    "escalate_all": escalate_all,
}
