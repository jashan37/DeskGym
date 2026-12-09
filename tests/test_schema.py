import re

import psycopg
import pytest

from deskgym.db import admin
from deskgym.db.tables import ENUMS, TABLES


@pytest.fixture
def schema_conn(make_scratch_db):
    with admin.connect(make_scratch_db()) as conn:
        admin.apply_schema(conn)
        conn.commit()
        yield conn


def test_schema_creates_every_table(schema_conn) -> None:
    rows = schema_conn.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
    ).fetchall()
    assert {r[0] for r in rows} == set(TABLES) | {"dataset_info"}


@pytest.mark.parametrize(("table", "column"), sorted(ENUMS))
def test_python_enums_match_schema_checks(schema_conn, table: str, column: str) -> None:
    # Postgres stores `col IN ('a', 'b')` as `col = ANY (ARRAY['a'::text, 'b'::text])`.
    defs = schema_conn.execute(
        "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
        "WHERE conrelid = %s::regclass AND contype = 'c'",
        (table,),
    ).fetchall()
    matching = [d for (d,) in defs if f"({column} = ANY" in d]
    assert len(matching) == 1, f"expected one CHECK on {table}.{column}, found {matching}"
    assert tuple(re.findall(r"'([^']*)'::text", matching[0])) == ENUMS[(table, column)]


def _insert_customer(conn, tier: str) -> None:
    conn.execute(
        "INSERT INTO customers (name, email, city, tier, created_at) "
        "VALUES ('A B', 'a@example.com', 'Pune', %s, '2026-01-01T00:00:00+05:30')",
        (tier,),
    )


def test_check_constraint_rejects_unknown_enum_value(schema_conn) -> None:
    with pytest.raises(psycopg.errors.CheckViolation):
        _insert_customer(schema_conn, "vip")
    schema_conn.rollback()


def test_check_constraint_rejects_delivery_before_shipping(schema_conn) -> None:
    _insert_customer(schema_conn, "gold")
    with pytest.raises(psycopg.errors.CheckViolation):
        schema_conn.execute(
            "INSERT INTO orders (customer_id, status, placed_at, promised_by, shipped_at, "
            "delivered_at, total_inr) VALUES (1, 'delivered', '2026-11-01T10:00:00+05:30', "
            "'2026-11-05T10:00:00+05:30', '2026-11-03T10:00:00+05:30', "
            "'2026-11-02T10:00:00+05:30', 100)"
        )
    schema_conn.rollback()


def test_identity_ids_are_assigned_when_omitted(schema_conn) -> None:
    _insert_customer(schema_conn, "standard")
    (cid,) = schema_conn.execute("SELECT id FROM customers").fetchone()
    assert cid == 1
    schema_conn.rollback()
