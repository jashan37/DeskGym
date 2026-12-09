import os
import subprocess
import sys
from collections import Counter

from deskgym.datagen import generate as gen
from deskgym.datagen.generate import build, exact_counts
from deskgym.db import admin
from deskgym.db.snapshot import canonical_hash, read_tables


def test_exact_counts_sum_to_total_and_follow_weights() -> None:
    counts = exact_counts(300, gen.TICKET_MIX)
    assert sum(counts.values()) == 300
    assert counts == {
        "refund": 105,
        "delay": 75,
        "damaged": 45,
        "wrong_item": 30,
        "account": 30,
        "other": 15,
    }
    assert sum(exact_counts(7, {"a": 0.5, "b": 0.5}).values()) == 7


def test_row_counts_match_targets(dataset42) -> None:
    counts = {table: len(rows) for table, rows in dataset42.items()}
    assert counts["customers"] == 500
    assert counts["products"] == 120
    assert counts["orders"] == 2000
    assert counts["tickets"] == 300
    assert counts["coupons"] == 40
    assert 5_500 <= counts["order_items"] <= 6_500  # "about 6,000"
    assert 60 <= counts["refunds"] <= 100  # "about 80"
    assert counts["tool_calls"] == 0  # the audit log starts empty


def test_exact_mixes_and_catalogue_shape(dataset42) -> None:
    tiers = Counter(c["tier"] for c in dataset42["customers"])
    assert tiers == {"standard": 375, "gold": 100, "platinum": 25}
    categories = Counter(t["category"] for t in dataset42["tickets"])
    assert categories == exact_counts(300, gen.TICKET_MIX)
    per_category = Counter(p["category"] for p in dataset42["products"])
    assert len(per_category) == 8 and set(per_category.values()) == {15}
    prices = [p["price_inr"] for p in dataset42["products"]]
    assert min(prices) >= gen.PRICE_MIN and max(prices) <= gen.PRICE_MAX


def test_emails_are_unique_and_use_reserved_domains(dataset42) -> None:
    emails = [c["email"] for c in dataset42["customers"]]
    assert len(set(emails)) == len(emails)
    assert all(e.split("@")[1] in gen.EMAIL_DOMAINS for e in emails)


def test_ticket_text_references_its_real_order(dataset42) -> None:
    for ticket in dataset42["tickets"]:
        if ticket["order_id"] is not None:
            assert f"#{ticket['order_id']}" in ticket["subject"] + ticket["body"]


def test_same_seed_gives_identical_database_and_other_seed_differs(make_scratch_db) -> None:
    hashes = []
    for seed in (42, 42, 43):
        db = make_scratch_db()
        build(seed, db)
        with admin.connect(db) as conn:
            hashes.append(canonical_hash(read_tables(conn)))
    assert hashes[0] == hashes[1]
    assert hashes[0] != hashes[2]


def test_loaded_database_matches_generated_rows(dataset42, seed42_db) -> None:
    # Catches lossy loading: dropped columns, rounding, timezone shifts.
    with admin.connect(seed42_db) as conn:
        assert canonical_hash(read_tables(conn)) == canonical_hash(dataset42)


def test_generation_ignores_python_hash_seed() -> None:
    # String hashing is randomised per process (PYTHONHASHSEED), so any iteration
    # over a set of strings would change the output between runs. Two processes
    # with different hash seeds must still produce identical data.
    code = (
        "from deskgym.datagen.generate import generate;"
        "from deskgym.db.snapshot import canonical_hash;"
        "print(canonical_hash(generate(42)))"
    )
    outputs = [
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        for hash_seed in ("0", "1")
    ]
    assert outputs[0] == outputs[1]


def test_identity_sequences_continue_after_loaded_ids(dataset42, seed42_db) -> None:
    with admin.connect(seed42_db) as conn:
        (new_id,) = conn.execute(
            "INSERT INTO coupons (customer_id, code, pct, cap_inr, issued_at, reason) "
            "VALUES (1, 'TEST', 5, 100, '2026-11-30T12:00:00+05:30', 'test') RETURNING id"
        ).fetchone()
        conn.rollback()  # keep the shared database unchanged
    assert new_id == len(dataset42["coupons"]) + 1


def test_dataset_info_records_seed_and_versions(seed42_db) -> None:
    with admin.connect(seed42_db) as conn:
        seed, faker_version = conn.execute(
            "SELECT seed, faker_version FROM dataset_info"
        ).fetchone()
    assert seed == 42
    assert faker_version == "40.69.0"
