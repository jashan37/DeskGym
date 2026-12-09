"""Integrity and distribution checks for the generated data.

    uv run python -m deskgym.datagen.validate     # checks deskgym_template, writes the report

validate(dataset) works on plain rows. It runs twice: on fresh generator
output before loading (fail fast), and on rows read back from Postgres (what
the episodes will actually see). Some checks overlap with schema CHECKs on
purpose. The CHECKs guard every runtime write, one row at a time. The
validator also covers cross-table rules a CHECK cannot express, and lists
every problem at once instead of stopping at the first bad row.
"""

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from decimal import Decimal
from pathlib import Path
from typing import Any

from psycopg.rows import dict_row

from deskgym import config
from deskgym.db import admin
from deskgym.db.snapshot import read_tables
from deskgym.db.tables import ENUMS, EVENT_TIMESTAMPS, FOREIGN_KEYS, TABLES, Dataset

SIM_NOW = config.SIM_NOW
# Which dates must be present for each order status: (shipped_at, delivered_at).
STATUS_DATES = {
    "placed": (False, False),
    "cancelled": (False, False),
    "shipped": (True, False),
    "delivered": (True, True),
    "returned": (True, True),
}


def check_foreign_keys(ds: Dataset) -> list[str]:
    ids = {table: {row["id"] for row in ds[table]} for table in TABLES}
    return [
        f"{child}.{row['id']}: {col}={row[col]} has no {parent} row"
        for child, col, parent in FOREIGN_KEYS
        for row in ds[child]
        if row[col] is not None and row[col] not in ids[parent]
    ]


def check_order_totals(ds: Dataset) -> list[str]:
    item_sums: defaultdict[int, Decimal] = defaultdict(Decimal)
    for item in ds["order_items"]:
        item_sums[item["order_id"]] += item["qty"] * item["unit_price_inr"]
    problems = []
    for order in ds["orders"]:
        if order["id"] not in item_sums:
            problems.append(f"orders.{order['id']}: has no items")
        elif order["total_inr"] != item_sums[order["id"]]:
            problems.append(
                f"orders.{order['id']}: total {order['total_inr']} != "
                f"sum of items {item_sums[order['id']]}"
            )
    return problems


def check_dates(ds: Dataset) -> list[str]:
    problems = []
    for o in ds["orders"]:
        chain = [t for t in (o["placed_at"], o["shipped_at"], o["delivered_at"]) if t is not None]
        if chain != sorted(chain):
            problems.append(f"orders.{o['id']}: placed <= shipped <= delivered is broken")
        if o["promised_by"] <= o["placed_at"]:
            problems.append(f"orders.{o['id']}: promised_by is not after placed_at")
        expected = STATUS_DATES.get(o["status"])  # unknown status: check_enums reports it
        actual = (o["shipped_at"] is not None, o["delivered_at"] is not None)
        if expected is not None and actual != expected:
            problems.append(f"orders.{o['id']}: dates {actual} don't fit status {o['status']}")

    for table, columns in EVENT_TIMESTAMPS.items():
        for row in ds[table]:
            for col in columns:
                if row[col] is not None and row[col] > SIM_NOW:
                    problems.append(f"{table}.{row['id']}: {col} is after SIM_NOW")

    placed = {o["id"]: o["placed_at"] for o in ds["orders"]}
    opened = {t["id"]: t["created_at"] for t in ds["tickets"]}
    for t in ds["tickets"]:
        if t["order_id"] in placed and t["created_at"] < placed[t["order_id"]]:
            problems.append(f"tickets.{t['id']}: opened before its order was placed")
    for m in ds["ticket_messages"]:
        if m["ticket_id"] in opened and m["created_at"] < opened[m["ticket_id"]]:
            problems.append(f"ticket_messages.{m['id']}: written before its ticket was opened")
    return problems


def check_refund_limits(ds: Dataset) -> list[str]:
    totals = {o["id"]: o["total_inr"] for o in ds["orders"]}
    refunded: defaultdict[int, Decimal] = defaultdict(Decimal)
    for refund in ds["refunds"]:
        refunded[refund["order_id"]] += refund["amount_inr"]
    return [
        f"orders.{order_id}: refunds {amount} exceed total {totals[order_id]}"
        for order_id, amount in sorted(refunded.items())
        if order_id in totals and amount > totals[order_id]
    ]


def check_enums(ds: Dataset) -> list[str]:
    return [
        f"{table}.{row['id']}: {col}={row[col]!r} is not one of {allowed}"
        for (table, col), allowed in ENUMS.items()
        for row in ds[table]
        if row[col] not in allowed
    ]


def check_ticket_order_owner(ds: Dataset) -> list[str]:
    owner = {o["id"]: o["customer_id"] for o in ds["orders"]}
    return [
        f"tickets.{t['id']}: order {t['order_id']} belongs to customer "
        f"{owner[t['order_id']]}, not {t['customer_id']}"
        for t in ds["tickets"]
        if t["order_id"] in owner and owner[t["order_id"]] != t["customer_id"]
    ]


CHECKS: dict[str, Callable[[Dataset], list[str]]] = {
    "foreign_keys": check_foreign_keys,
    "order_totals": check_order_totals,
    "dates": check_dates,
    "refund_limits": check_refund_limits,
    "enums": check_enums,
    "ticket_order_owner": check_ticket_order_owner,
}


def validate(ds: Dataset) -> dict[str, list[str]]:
    """Run every check. Maps check name -> problems found (an empty list means it passed)."""
    return {name: check(ds) for name, check in CHECKS.items()}


def failed_checks(results: dict[str, list[str]]) -> list[str]:
    return [name for name, problems in results.items() if problems]


# --- Distribution summary ---------------------------------------------------------
def _shares(values: Iterable[Any]) -> dict[str, float]:
    counts = Counter(values)
    total = sum(counts.values())
    return {str(k): round(v / total, 4) for k, v in sorted(counts.items())}


def summarize(ds: Dataset) -> dict[str, Any]:
    customers, orders, items = ds["customers"], ds["orders"], ds["order_items"]
    per_customer = Counter(o["customer_id"] for o in orders)
    counts = sorted((per_customer.get(c["id"], 0) for c in customers), reverse=True)
    top_n = math.ceil(0.2 * len(customers))
    reached = [o for o in orders if o["delivered_at"] is not None]
    prices = sorted(p["price_inr"] for p in ds["products"])
    return {
        "row_counts": {table: len(ds[table]) for table in TABLES},
        "tier_mix": _shares(c["tier"] for c in customers),
        "customers_with_orders": len(per_customer),
        "order_share_of_top_20pct_customers": round(sum(counts[:top_n]) / len(orders), 4),
        "late_delivery_rate": round(
            sum(o["delivered_at"] > o["promised_by"] for o in reached) / len(reached), 4
        ),
        "damaged_item_rate": round(sum(i["damaged"] for i in items) / len(items), 4),
        "ticket_category_mix": _shares(t["category"] for t in ds["tickets"]),
        "ticket_status_mix": _shares(t["status"] for t in ds["tickets"]),
        "order_status_mix": _shares(o["status"] for o in orders),
        "product_price_inr": {
            "min": float(prices[0]),
            "median": float(prices[len(prices) // 2]),
            "max": float(prices[-1]),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a DeskGym database and report on it.")
    parser.add_argument("--db", default=config.TEMPLATE_DB)
    parser.add_argument("--out", type=Path, default=config.REPORTS_DIR / "data_report.json")
    args = parser.parse_args(argv)

    with admin.connect(args.db) as conn:
        ds = read_tables(conn)
        info = conn.cursor(row_factory=dict_row).execute("SELECT * FROM dataset_info").fetchone()
    if info is None:
        print(f"{args.db} has no dataset_info row; build it with deskgym.datagen.generate")
        return 1

    results = validate(ds)
    report = {
        "commands": [
            f"uv run python -m deskgym.datagen.generate --seed {info['seed']} --db {args.db}",
            f"uv run python -m deskgym.datagen.validate --db {args.db}",
        ],
        "database": args.db,
        "seed": info["seed"],
        "sim_now": SIM_NOW.isoformat(),
        "library_versions": {"faker": info["faker_version"], "numpy": info["numpy_version"]},
        "generation_time_ms": {
            "generate": float(info["generate_ms"]),
            "load": float(info["load_ms"]),
        },
        "checks": {
            name: {"passed": not problems, "problems": len(problems), "examples": problems[:5]}
            for name, problems in results.items()
        },
        **summarize(ds),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    for name, problems in results.items():
        print(f"{'PASS' if not problems else 'FAIL'}  {name}  ({len(problems)} problems)")
    print(f"wrote {args.out}")
    return 1 if failed_checks(results) else 0


if __name__ == "__main__":
    sys.exit(main())
