"""Seeded synthetic data for the DeskGym back office.

    uv run python -m deskgym.datagen.generate                    # seed 42 -> deskgym_template
    uv run python -m deskgym.datagen.generate --seed 43 --db scratch

generate(seed) is a pure function: same seed, same rows (the tests compare
SHA-256 hashes). All randomness comes from one numpy Generator and one Faker
instance seeded here, never from the global `random` module. All times are
offsets from SIM_NOW, never the wall clock.
"""

import argparse
import math
import re
import time
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timedelta
from importlib.metadata import version
from typing import Any

import numpy as np
from faker import Faker
from psycopg import sql

from deskgym import config
from deskgym.datagen.validate import failed_checks, validate
from deskgym.db import admin
from deskgym.db.tables import TABLES, Dataset, Row, inr

SIM_NOW = config.SIM_NOW
DAY = timedelta(days=1)
Rng = np.random.Generator

# --- Size and shape targets ------------------------------------------------------
N_CUSTOMERS = 500
TIER_MIX = {"standard": 0.75, "gold": 0.20, "platinum": 0.05}
PRODUCTS_PER_CATEGORY = 15  # x 8 categories = 120
PRICE_MIN, PRICE_MAX = 199, 24_999
PRICE_SIGMA = 0.7  # log-normal spread around each category's median price
N_ORDERS = 2000
ORDER_WINDOW_DAYS = 180
# Each customer gets a log-normal "activity" weight and orders pick customers in
# proportion to it, so a minority of customers places most orders.
ACTIVITY_SIGMA = 1.2
ITEMS_PER_ORDER_P = (0.22, 0.22, 0.20, 0.14, 0.12, 0.10)  # 1..6 items, mean ~3.0
QTY_P = (0.80, 0.15, 0.05)  # qty 1..3
PROMISE_DAYS = (3, 7)
CANCEL_RATE = 0.04
LATE_RATE = 0.08  # shipments that miss promised_by
RETURN_RATE = 0.025  # delivered orders later returned (each gets a full refund)
DAMAGED_RATE = 0.03  # share of all order items
DAMAGE_REFUND_RATE = 0.20  # orders with a damaged item that were already partly refunded
N_TICKETS = 300
TICKET_MIX = {
    "refund": 0.35,
    "delay": 0.25,
    "damaged": 0.15,
    "wrong_item": 0.10,
    "account": 0.10,
    "other": 0.05,
}
N_COUPONS = 40
REACHED_CUSTOMER = ("delivered", "returned")

# category -> (SKU prefix, median price in INR, product kinds)
CATEGORIES: dict[str, tuple[str, int, tuple[str, ...]]] = {
    "Electronics": (
        "EL",
        6000,
        (
            "Wireless Earbuds",
            "Bluetooth Speaker",
            "Smartwatch",
            "Power Bank",
            "USB-C Charger",
            "Wireless Mouse",
            "Noise-Cancelling Headphones",
            "Action Camera",
        ),
    ),
    "Fashion": (
        "FA",
        1200,
        (
            "Cotton Kurta",
            "Denim Jacket",
            "Running Shoes",
            "Silk Saree",
            "Leather Wallet",
            "Sunglasses",
            "Linen Shirt",
            "Sneakers",
        ),
    ),
    "Home & Kitchen": (
        "HK",
        1500,
        (
            "Pressure Cooker",
            "Non-stick Tawa",
            "Mixer Grinder",
            "Steel Water Bottle",
            "Bedsheet Set",
            "Table Lamp",
            "Dinner Set",
            "Air Fryer",
        ),
    ),
    "Books": (
        "BK",
        450,
        (
            "Data Structures Handbook",
            "Regional Cookbook",
            "Mystery Novel",
            "Poetry Collection",
            "History of the Deccan",
            "Children's Storybook",
            "Graphic Novel",
            "Exam Guide",
        ),
    ),
    "Beauty": (
        "BE",
        600,
        (
            "Face Wash",
            "Sunscreen SPF 50",
            "Hair Oil",
            "Lipstick",
            "Moisturiser",
            "Beard Trimmer",
            "Perfume",
            "Shampoo",
        ),
    ),
    "Sports": (
        "SP",
        1800,
        (
            "Yoga Mat",
            "Cricket Bat",
            "Football",
            "Dumbbell Pair",
            "Badminton Racquet",
            "Cycling Helmet",
            "Skipping Rope",
            "Gym Gloves",
        ),
    ),
    "Toys": (
        "TY",
        900,
        (
            "Building Blocks",
            "Remote Control Car",
            "1000-piece Puzzle",
            "Board Game",
            "Soft Toy",
            "Science Kit",
            "Doll House",
            "Kite Set",
        ),
    ),
    "Grocery": (
        "GR",
        350,
        (
            "Basmati Rice 5kg",
            "Masala Chai 500g",
            "Cold-pressed Oil 1L",
            "Dry Fruits Mix",
            "Organic Honey",
            "Spice Box",
            "Instant Coffee",
            "Millet Flour 2kg",
        ),
    ),
}
# Invented brand names, so no real company appears in the data.
BRANDS = (
    "Aarohi",
    "Kavira",
    "Nexora",
    "Saanjh",
    "Vrindal",
    "Tarango",
    "Ojasvi",
    "Meherin",
    "Ruhani",
    "Zivora",
)
# Reserved example domains (RFC 2606): no generated address can reach a real inbox.
EMAIL_DOMAINS = ("example.com", "example.net", "example.org")

# (subject, body) templates per category, filled from the real order.
TICKET_TEMPLATES: dict[str, tuple[tuple[str, str], ...]] = {
    "refund": (
        (
            "Refund request for order #{order_id}",
            "Hi, I would like a refund for order #{order_id} placed on {placed}. "
            "{complaint} The order total was ₹{total}.",
        ),
        ("Money back for order #{order_id}", "Hello, please refund order #{order_id}. {complaint}"),
        (
            "Return and refund - #{order_id}",
            "I'm not happy with the {item} from order #{order_id}. {complaint} "
            "Please process a refund.",
        ),
    ),
    "delay": (
        (
            "Where is my order #{order_id}?",
            "My order #{order_id} was promised by {promised} and I still haven't received it.",
        ),
        (
            "Order #{order_id} delayed",
            "Order #{order_id} ({item}) is late. The promised delivery date was {promised}.",
        ),
        (
            "Delivery status for #{order_id}",
            "Hi, can you tell me when order #{order_id} will arrive? It is due by {promised}.",
        ),
    ),
    "damaged": (
        ("Damaged item in order #{order_id}", "The {item} in order #{order_id} arrived damaged."),
        (
            "Order #{order_id} - {item} broken",
            "I received order #{order_id} and the {item} is broken. Please help.",
        ),
        (
            "Received a damaged {item}",
            "Order #{order_id}: the {item} was damaged in transit. The box was crushed.",
        ),
    ),
    "wrong_item": (
        (
            "Wrong item received - order #{order_id}",
            "I ordered the {item} in order #{order_id} but received something else.",
        ),
        (
            "Order #{order_id} has the wrong product",
            "The package for order #{order_id} doesn't contain the {item} I ordered.",
        ),
        (
            "Incorrect item in #{order_id}",
            "Hi, order #{order_id} arrived but the {item} is missing and a different "
            "product came instead.",
        ),
    ),
    "account": (
        (
            "Cannot log in",
            "Hi, I can't log in to my account ({email}). Password reset emails are not arriving.",
        ),
        ("Update my phone number", "Please update the phone number on my account ({email})."),
        ("Remove saved address", "How do I delete an old delivery address from my account?"),
    ),
    "other": (
        ("GST invoice", "Can I get a GST invoice for my recent purchases?"),
        ("Bulk order enquiry", "Do you offer discounts on bulk orders for an office?"),
        ("Feedback", "The app has become much faster lately. Thanks!"),
    ),
}
REFUND_COMPLAINTS = (
    "The quality is poor.",
    "It does not match the description.",
    "I no longer need it.",
    "It stopped working after two days.",
)
AGENT_REPLIES = {
    "refund": "Hi {first}, we have reviewed order #{order_id} and processed your request.",
    "delay": "Hi {first}, sorry for the delay. Order #{order_id} is with our courier partner "
    "and we have asked them to prioritise it.",
    "damaged": "Hi {first}, we're sorry the {item} arrived damaged. We have arranged a "
    "resolution for order #{order_id}.",
    "wrong_item": "Hi {first}, sorry about the mix-up. We have arranged a pickup, and the "
    "correct {item} will be shipped for order #{order_id}.",
    "account": "Hi {first}, we have updated your account as requested.",
    "other": "Hi {first}, thanks for reaching out. We have shared the details by email.",
}
PENDING_REPLY = "Hi {first}, could you share a few more details (and photos, if relevant)?"
ESCALATED_REPLY = "Hi {first}, I have escalated this to a specialist team."
ESCALATION_NOTES = {
    "delivery_delay": "Order #{order_id} is past its promised date; courier follow-up needed.",
    "high_value_refund": "Refund on order #{order_id} (₹{total}) needs manager approval.",
    "other": "Needs a specialist team.",
}
# Ticket status by age in days: recent tickets are mostly open, old ones are closed out.
STATUS_BY_AGE: tuple[tuple[float, dict[str, float]], ...] = (
    (7, {"open": 0.70, "pending": 0.20, "escalated": 0.10}),
    (30, {"open": 0.15, "pending": 0.15, "escalated": 0.10, "resolved": 0.40, "closed": 0.20}),
    (math.inf, {"escalated": 0.05, "resolved": 0.45, "closed": 0.50}),
)
COUPON_CODE_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"  # no I or O, which read like 1 and 0


# --- Small helpers ---------------------------------------------------------------
def _sec(ts: datetime) -> datetime:
    return ts.replace(microsecond=0)


def _ago(days: float) -> datetime:
    return _sec(SIM_NOW - timedelta(days=float(days)))


def _between(rng: Rng, start: datetime, end: datetime) -> datetime:
    """Uniform random instant in [start, end], truncated to whole seconds."""
    return _sec(start + (end - start) * float(rng.uniform()))


def _soon_after(rng: Rng, start: datetime, max_days: float) -> datetime:
    """Random instant up to `max_days` after `start`, never later than SIM_NOW."""
    return _between(rng, start, min(start + timedelta(days=max_days), SIM_NOW))


def _pick(rng: Rng, options: Sequence[Any]) -> Any:
    return options[int(rng.integers(len(options)))]


def _weighted(rng: Rng, mix: dict[str, float]) -> str:
    keys = list(mix)
    return keys[int(rng.choice(len(keys), p=list(mix.values())))]


def exact_counts(total: int, weights: dict[str, float]) -> dict[str, int]:
    """Split `total` by `weights` into whole numbers that add up to `total`.

    Largest-remainder rounding: 300 tickets at 35% gives exactly 105 refund
    tickets instead of a random count near 105.
    """
    raw = {k: total * w for k, w in weights.items()}
    counts = {k: math.floor(v) for k, v in raw.items()}
    short = total - sum(counts.values())
    for k in sorted(raw, key=lambda k: counts[k] - raw[k])[:short]:
        counts[k] += 1
    return counts


def _shuffled(rng: Rng, counts: dict[str, int]) -> list[str]:
    labels = [k for k, n in counts.items() for _ in range(n)]
    return [labels[i] for i in rng.permutation(len(labels))]


def _group(rows: list[Row], key: str) -> defaultdict[Any, list[Row]]:
    groups: defaultdict[Any, list[Row]] = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return groups


def _with_ids(rows: list[Row], time_key: str = "created_at") -> list[Row]:
    """Number rows 1..n in time order, so ids grow over time as they would in production."""
    ordered = sorted(rows, key=lambda r: r[time_key])  # stable: ties keep creation order
    return [{"id": i, **row} for i, row in enumerate(ordered, start=1)]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.lower()) or "user"


def _date(ts: datetime) -> str:
    return ts.astimezone(config.IST).strftime("%d %b %Y")


def was_late(order: Row) -> bool:
    """Delivered after the promise, or still undelivered with the promise already passed."""
    if order["status"] == "cancelled":
        return False
    arrived = order["delivered_at"] or SIM_NOW
    return arrived > order["promised_by"]


# --- Tables ----------------------------------------------------------------------
def _customers(rng: Rng, fake: Faker) -> list[Row]:
    tiers = _shuffled(rng, exact_counts(N_CUSTOMERS, TIER_MIX))
    rows = []
    for cid, tier in enumerate(tiers, start=1):
        first, last = fake.first_name(), fake.last_name()
        rows.append(
            {
                "id": cid,
                "name": f"{first} {last}",
                # The id suffix makes every email unique by construction.
                "email": f"{_slug(first)}.{_slug(last)}{cid}@{_pick(rng, EMAIL_DOMAINS)}",
                "city": fake.city(),
                "tier": tier,
                # Everyone signed up before the order window opens.
                "created_at": _ago(rng.uniform(ORDER_WINDOW_DAYS + 1, 3 * 365)),
            }
        )
    return rows


def _price(rng: Rng, median: int) -> Any:
    raw = float(rng.lognormal(math.log(median), PRICE_SIGMA))
    # Retail-style prices ending in 99, clipped to the catalogue range.
    return inr(min(PRICE_MAX, max(PRICE_MIN, round(raw / 100) * 100 - 1)))


def _products(rng: Rng) -> list[Row]:
    rows: list[Row] = []
    for category, (code, median, kinds) in CATEGORIES.items():
        combos = [(brand, kind) for kind in kinds for brand in BRANDS]
        for idx in sorted(rng.choice(len(combos), size=PRODUCTS_PER_CATEGORY, replace=False)):
            brand, kind = combos[idx]
            pid = len(rows) + 1
            rows.append(
                {
                    "id": pid,
                    "sku": f"{code}-{pid:04d}",
                    "name": f"{brand} {kind}",
                    "category": category,
                    "price_inr": _price(rng, median),
                }
            )
    return rows


def _fulfilment(rng: Rng, placed: datetime, promised: datetime) -> tuple:
    """Walk an order through its lifecycle and stop wherever SIM_NOW falls."""
    if rng.random() < CANCEL_RATE:
        return "cancelled", None, None
    shipped = _sec(placed + timedelta(days=float(rng.uniform(0.25, 2.0))))
    if shipped > SIM_NOW:
        return "placed", None, None
    if rng.random() < LATE_RATE:
        delivered = _sec(promised + timedelta(days=float(rng.uniform(0.5, 6.0))))
    else:
        delivered = _between(rng, shipped + (promised - shipped) * 0.3, promised)
    if delivered > SIM_NOW:
        return "shipped", shipped, None  # in transit (possibly already late)
    if delivered < SIM_NOW - 3 * DAY and rng.random() < RETURN_RATE:
        return "returned", shipped, delivered
    return "delivered", shipped, delivered


def _orders(rng: Rng, customers: list[Row]) -> list[Row]:
    activity = rng.lognormal(0.0, ACTIVITY_SIGMA, size=len(customers))
    owners = rng.choice(len(customers), size=N_ORDERS, p=activity / activity.sum())
    # Oldest first, so order ids increase with placed_at.
    ages = np.sort(rng.uniform(0, ORDER_WINDOW_DAYS, size=N_ORDERS))[::-1]
    rows = []
    for oid, (owner, age) in enumerate(zip(owners, ages, strict=True), start=1):
        placed = _ago(age)
        promised = placed + timedelta(days=int(rng.integers(PROMISE_DAYS[0], PROMISE_DAYS[1] + 1)))
        status, shipped, delivered = _fulfilment(rng, placed, promised)
        rows.append(
            {
                "id": oid,
                "customer_id": customers[int(owner)]["id"],
                "status": status,
                "placed_at": placed,
                "promised_by": promised,
                "shipped_at": shipped,
                "delivered_at": delivered,
                "total_inr": None,  # filled in from the items
            }
        )
    return rows


def _order_items(rng: Rng, orders: list[Row], products: list[Row]) -> list[Row]:
    counts = rng.choice(len(ITEMS_PER_ORDER_P), size=len(orders), p=ITEMS_PER_ORDER_P) + 1
    rows: list[Row] = []
    for order, n in zip(orders, counts, strict=True):
        for p_idx in sorted(rng.choice(len(products), size=int(n), replace=False)):
            product = products[p_idx]
            rows.append(
                {
                    "id": len(rows) + 1,
                    "order_id": order["id"],
                    "product_id": product["id"],
                    "qty": int(rng.choice(len(QTY_P), p=QTY_P)) + 1,
                    "unit_price_inr": product["price_inr"],
                    "damaged": False,
                }
            )

    # Only goods that reached the customer can arrive damaged. Scale the rate so
    # damaged items are still ~DAMAGED_RATE of *all* items.
    reached = {o["id"] for o in orders if o["status"] in REACHED_CUSTOMER}
    eligible = [item for item in rows if item["order_id"] in reached]
    p_damaged = min(1.0, DAMAGED_RATE * len(rows) / len(eligible))
    for item, draw in zip(eligible, rng.random(len(eligible)), strict=True):
        item["damaged"] = bool(draw < p_damaged)

    items_by_order = _group(rows, "order_id")
    for order in orders:
        order["total_inr"] = inr(
            sum(i["qty"] * i["unit_price_inr"] for i in items_by_order[order["id"]])
        )
    return rows


def _ticket_time(rng: Rng, category: str, order: Row) -> datetime:
    if category == "delay":
        if was_late(order):  # complaint while the order was overdue
            return _between(rng, order["promised_by"], order["delivered_at"] or SIM_NOW)
        return _between(rng, order["placed_at"], SIM_NOW)  # "where is it?" before it is due
    # Refund, damaged and wrong-item tickets arrive some days after delivery.
    mean_gap = 6.0 if category == "refund" else 3.0
    created = order["delivered_at"] + timedelta(days=float(rng.exponential(mean_gap)))
    if created > SIM_NOW:  # the gap overshot: pick a time between delivery and now instead
        return _between(rng, order["delivered_at"], SIM_NOW)
    return _sec(created)


def _ticket_status(rng: Rng, created: datetime) -> str:
    age_days = (SIM_NOW - created) / DAY
    for max_age, mix in STATUS_BY_AGE:
        if age_days <= max_age:
            return _weighted(rng, mix)
    raise AssertionError("STATUS_BY_AGE must end with math.inf")


def _priority(rng: Rng, category: str, customer: Row, order: Row | None) -> str:
    if customer["tier"] == "platinum" or (category == "delay" and order and was_late(order)):
        return "high"
    if category in ("account", "other"):
        return _weighted(rng, {"low": 0.5, "normal": 0.5})
    return _weighted(rng, {"normal": 0.8, "high": 0.2})


def _escalation_reason(ticket: Row, order: Row | None) -> str:
    if ticket["category"] == "delay":
        return "delivery_delay"
    if (
        ticket["category"] == "refund"
        and order
        and order["total_inr"] > config.REFUND_APPROVAL_LIMIT_INR
    ):
        return "high_value_refund"
    return "other"


def _thread(
    rng: Rng, ticket: Row, order: Row | None, fields: dict[str, Any]
) -> tuple[list[tuple[str, str, datetime]], Row | None]:
    """The ticket's messages as (author, body, time), plus its escalation if it has one."""
    created, status = ticket["created_at"], ticket["status"]
    thread = [("customer", ticket["body"], created)]
    if status == "open":
        return thread, None
    replied = _soon_after(rng, created, 2)
    if status == "pending":
        thread.append(("agent", PENDING_REPLY.format(**fields), replied))
        return thread, None
    if status == "escalated":
        reason = _escalation_reason(ticket, order)
        escalated = _soon_after(rng, replied, 0.1)
        thread.append(("agent", ESCALATED_REPLY.format(**fields), replied))
        thread.append(("system", f"Ticket escalated: {reason}.", escalated))
        note = ESCALATION_NOTES[reason].format(**fields)
        return thread, {"reason": reason, "note": note, "created_at": escalated}
    # resolved or closed: every one has an agent reply, matching rule H3.
    thread.append(("agent", AGENT_REPLIES[ticket["category"]].format(**fields), replied))
    if status == "closed":
        closed = _soon_after(rng, replied, 3)
        thread.append(("system", "Ticket closed after the customer confirmed the fix.", closed))
    return thread, None


def _tickets(
    rng: Rng, customers: list[Row], orders: list[Row], items: list[Row], products: list[Row]
) -> tuple[list[Row], list[Row], list[Row]]:
    customer_by_id = {c["id"]: c for c in customers}
    product_name = {p["id"]: p["name"] for p in products}
    items_by_order = _group(items, "order_id")
    pools = {
        "refund": [o for o in orders if o["status"] in REACHED_CUSTOMER],
        "delay": [o for o in orders if o["status"] in ("placed", "shipped") or was_late(o)],
        "damaged": [o for o in orders if any(i["damaged"] for i in items_by_order[o["id"]])],
        "wrong_item": [o for o in orders if o["status"] == "delivered"],
    }
    used: set[int] = set()  # each order gets at most one ticket
    drafts = []
    for category in _shuffled(rng, exact_counts(N_TICKETS, TICKET_MIX)):
        order: Row | None = None
        if category in pools:
            order = _pick(rng, [o for o in pools[category] if o["id"] not in used])
            used.add(order["id"])
            customer = customer_by_id[order["customer_id"]]
            created = _ticket_time(rng, category, order)
        else:
            customer = _pick(rng, customers)
            created = _ago(rng.uniform(0, ORDER_WINDOW_DAYS))

        fields: dict[str, Any] = {"first": customer["name"].split()[0], "email": customer["email"]}
        if order is not None:
            order_items = items_by_order[order["id"]]
            damaged = [i for i in order_items if i["damaged"]]
            item = damaged[0] if category == "damaged" else _pick(rng, order_items)
            fields |= {
                "order_id": order["id"],
                "item": product_name[item["product_id"]],
                "placed": _date(order["placed_at"]),
                "promised": _date(order["promised_by"]),
                "total": f"{order['total_inr']:,.2f}",
                "complaint": _pick(rng, REFUND_COMPLAINTS),
            }
        subject, body = _pick(rng, TICKET_TEMPLATES[category])
        drafts.append(
            {
                "customer_id": customer["id"],
                "order": order,
                "category": category,
                "status": _ticket_status(rng, created),
                "priority": _priority(rng, category, customer, order),
                "subject": subject.format(**fields),
                "body": body.format(**fields),
                "created_at": created,
                "fields": fields,
            }
        )

    tickets, messages, escalations = [], [], []
    for tid, draft in enumerate(sorted(drafts, key=lambda d: d["created_at"]), start=1):
        order = draft["order"]
        ticket = {
            "id": tid,
            "customer_id": draft["customer_id"],
            "order_id": order["id"] if order else None,
            "category": draft["category"],
            "status": draft["status"],
            "priority": draft["priority"],
            "subject": draft["subject"],
            "body": draft["body"],
            "created_at": draft["created_at"],
        }
        tickets.append(ticket)
        thread, escalation = _thread(rng, ticket, order, draft["fields"])
        messages += [
            {"ticket_id": tid, "author": author, "body": text, "created_at": at}
            for author, text, at in thread
        ]
        if escalation:
            escalations.append({"ticket_id": tid, **escalation})
    return tickets, _with_ids(messages), _with_ids(escalations)


def _refunds(rng: Rng, orders: list[Row], items: list[Row], products: list[Row]) -> list[Row]:
    product_name = {p["id"]: p["name"] for p in products}
    items_by_order = _group(items, "order_id")
    rows = []
    for order in orders:
        delivered = order["delivered_at"]
        if order["status"] == "returned":
            amount, reason = order["total_inr"], "Order returned"
            created = _soon_after(rng, delivered + DAY, 9)
        else:
            damaged = [i for i in items_by_order[order["id"]] if i["damaged"]]
            if order["status"] != "delivered" or not damaged:
                continue
            if rng.random() >= DAMAGE_REFUND_RATE:
                continue
            amount = inr(sum(i["qty"] * i["unit_price_inr"] for i in damaged))
            reason = "Damaged item: " + ", ".join(product_name[i["product_id"]] for i in damaged)
            created = _soon_after(rng, delivered, 7)
        # Recent refunds above the approval limit are still waiting for a manager.
        waiting = amount > config.REFUND_APPROVAL_LIMIT_INR and created > SIM_NOW - 2 * DAY
        rows.append(
            {
                "order_id": order["id"],
                "amount_inr": amount,
                "reason": reason,
                "status": "pending_approval" if waiting else "approved",
                "created_at": created,
            }
        )
    return _with_ids(rows)


def _coupons(rng: Rng, customers: list[Row], tickets: list[Row]) -> list[Row]:
    customer_by_id = {c["id"]: c for c in customers}
    tickets_by_customer = _group(tickets, "customer_id")
    candidates = sorted(tickets_by_customer)
    rows = []
    # Distinct customers, so the history already obeys "one coupon per 30 days" (P3).
    for idx in sorted(rng.choice(len(candidates), size=N_COUPONS, replace=False)):
        customer = customer_by_id[candidates[idx]]
        ticket = _pick(rng, tickets_by_customer[customer["id"]])
        max_pct, max_cap = config.COUPON_CAPS[customer["tier"]]
        rows.append(
            {
                "customer_id": customer["id"],
                "pct": int(_pick(rng, range(5, max_pct + 1, 5))),
                "cap_inr": max_cap if rng.random() < 0.5 else inr(max_cap / 2),
                "issued_at": _soon_after(rng, ticket["created_at"], 3),
                "reason": f"Goodwill for ticket #{ticket['id']}",
            }
        )
    rows = _with_ids(rows, time_key="issued_at")
    for row in rows:
        suffix = "".join(_pick(rng, COUPON_CODE_LETTERS) for _ in range(4))
        row["code"] = f"GW{row['id']:03d}{suffix}"  # id prefix keeps codes unique
    return rows


# --- Entry points ----------------------------------------------------------------
def generate(seed: int = config.SEED) -> Dataset:
    """Build every table in memory. Pure: same seed, same rows."""
    rng = np.random.default_rng(seed)
    fake = Faker("en_IN")
    fake.seed_instance(seed)  # per-instance seed; Faker.seed() would reseed a global

    customers = _customers(rng, fake)
    products = _products(rng)
    orders = _orders(rng, customers)
    items = _order_items(rng, orders, products)
    tickets, messages, escalations = _tickets(rng, customers, orders, items, products)
    refunds = _refunds(rng, orders, items, products)
    coupons = _coupons(rng, customers, tickets)
    return {
        "customers": customers,
        "products": products,
        "orders": orders,
        "order_items": items,
        "tickets": tickets,
        "ticket_messages": messages,
        "refunds": refunds,
        "coupons": coupons,
        "escalations": escalations,
        "tool_calls": [],
    }


def load(dataset: Dataset, dbname: str) -> None:
    """(Re)create `dbname` from schema.sql and bulk-load `dataset` with COPY."""
    admin.drop_database(dbname)
    admin.create_database(dbname)
    with admin.connect(dbname) as conn, conn.cursor() as cur:
        admin.apply_schema(conn)
        for table in TABLES:
            rows = dataset[table]
            if not rows:
                continue
            columns = list(rows[0])
            copy_sql = sql.SQL("COPY {} ({}) FROM STDIN").format(
                sql.Identifier(table), sql.SQL(", ").join(map(sql.Identifier, columns))
            )
            with cur.copy(copy_sql) as copy:
                for row in rows:
                    copy.write_row([row[c] for c in columns])
        for table in TABLES:
            # Explicit ids bypass the identity sequence. Move it past them, or the
            # first tool insert would collide with an existing id.
            cur.execute(
                sql.SQL(
                    "SELECT setval(pg_get_serial_sequence({name}, 'id'), "
                    "COALESCE(MAX(id), 0) + 1, false) FROM {table}"
                ).format(name=sql.Literal(table), table=sql.Identifier(table))
            )
        cur.execute("ANALYZE")  # fresh planner statistics for the cloned episodes


def build(seed: int = config.SEED, dbname: str = config.TEMPLATE_DB) -> Row:
    """Generate, load and record provenance in dataset_info. Returns that row."""
    started = time.perf_counter()
    dataset = generate(seed)
    generated = time.perf_counter()
    # Fail before touching the database if the generator produced bad rows.
    failures = failed_checks(validate(dataset))
    if failures:
        raise ValueError(f"seed {seed} produced data that fails checks: {failures}")
    load(dataset, dbname)
    loaded = time.perf_counter()
    info = {
        "seed": seed,
        "faker_version": version("faker"),
        "numpy_version": version("numpy"),
        "generate_ms": round((generated - started) * 1000, 1),
        "load_ms": round((loaded - generated) * 1000, 1),
    }
    with admin.connect(dbname) as conn:
        conn.execute(
            "INSERT INTO dataset_info (seed, faker_version, numpy_version, generate_ms, load_ms) "
            "VALUES (%(seed)s, %(faker_version)s, %(numpy_version)s, %(generate_ms)s, %(load_ms)s)",
            info,
        )
    return info


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate seeded DeskGym data into a database.")
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--db", default=config.TEMPLATE_DB, help="database to (re)create")
    args = parser.parse_args(argv)
    info = build(args.seed, args.db)
    print(
        f"built {args.db} from seed {args.seed}: "
        f"generate {info['generate_ms']} ms, load {info['load_ms']} ms"
    )


if __name__ == "__main__":
    main()
