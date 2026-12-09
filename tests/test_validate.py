import copy
import json
from datetime import timedelta
from decimal import Decimal

import pytest

from deskgym.config import SIM_NOW
from deskgym.datagen import validate as val
from deskgym.db import admin
from deskgym.db.snapshot import read_tables


def _first(rows, predicate):
    return next(row for row in rows if predicate(row))


def _delivered(ds):
    return _first(ds["orders"], lambda o: o["status"] == "delivered")


# --- One hand-corrupted fixture per check --------------------------------------
def dangling_product(ds):
    ds["order_items"][0]["product_id"] = 99_999


def total_off_by_one_rupee(ds):
    ds["orders"][0]["total_inr"] += Decimal("1.00")


def shipped_after_delivered(ds):
    order = _delivered(ds)
    order["shipped_at"] = order["delivered_at"] + timedelta(days=1)


def delivered_in_the_future(ds):
    _delivered(ds)["delivered_at"] = SIM_NOW + timedelta(days=1)


def refund_above_total(ds):
    refund = ds["refunds"][0]
    order = _first(ds["orders"], lambda o: o["id"] == refund["order_id"])
    refund["amount_inr"] = order["total_inr"] + Decimal("1.00")


def unknown_ticket_category(ds):
    ds["tickets"][0]["category"] = "complaint"


def ticket_order_of_other_customer(ds):
    ticket = _first(ds["tickets"], lambda t: t["order_id"] is not None)
    ticket["customer_id"] = _first(ds["customers"], lambda c: c["id"] != ticket["customer_id"])[
        "id"
    ]


CORRUPTIONS = [
    ("foreign_keys", dangling_product),
    ("order_totals", total_off_by_one_rupee),
    ("dates", shipped_after_delivered),
    ("dates", delivered_in_the_future),
    ("refund_limits", refund_above_total),
    ("enums", unknown_ticket_category),
    ("ticket_order_owner", ticket_order_of_other_customer),
]


def test_every_check_has_a_corrupted_fixture() -> None:
    assert {check for check, _ in CORRUPTIONS} == set(val.CHECKS)


def test_generated_data_passes_every_check(dataset42) -> None:
    assert val.failed_checks(val.validate(dataset42)) == []


def test_loaded_database_passes_every_check(seed42_db) -> None:
    with admin.connect(seed42_db) as conn:
        assert val.failed_checks(val.validate(read_tables(conn))) == []


@pytest.mark.parametrize(
    ("check", "corrupt"), CORRUPTIONS, ids=[c.__name__ for _, c in CORRUPTIONS]
)
def test_corruption_fails_exactly_its_check(dataset42, check, corrupt) -> None:
    ds = copy.deepcopy(dataset42)  # the session fixture is shared
    corrupt(ds)
    assert val.failed_checks(val.validate(ds)) == [check]


def test_summary_hits_the_spec_targets(dataset42) -> None:
    stats = val.summarize(dataset42)
    assert stats["tier_mix"] == {"gold": 0.2, "platinum": 0.05, "standard": 0.75}
    assert stats["order_share_of_top_20pct_customers"] > 0.5  # a minority places most orders
    assert 0.05 <= stats["late_delivery_rate"] <= 0.11  # "about 8%"
    assert 0.02 <= stats["damaged_item_rate"] <= 0.04  # "about 3%"


def test_cli_writes_report_and_exits_zero(seed42_db, tmp_path) -> None:
    out = tmp_path / "report.json"
    assert val.main(["--db", seed42_db, "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["seed"] == 42
    assert all(c["passed"] for c in report["checks"].values())
    assert report["row_counts"]["customers"] == 500
