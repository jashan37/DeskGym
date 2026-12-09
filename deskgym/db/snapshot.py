"""Read whole tables into plain Python rows, and hash rows canonically.

Used by the determinism tests and the validator now, and by the grader's
before/after diff later.
"""

import hashlib
import json
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

from deskgym.db.tables import TABLES, Dataset


def read_tables(conn: psycopg.Connection, tables: tuple[str, ...] = TABLES) -> Dataset:
    out: Dataset = {}
    with conn.cursor(row_factory=dict_row) as cur:
        for table in tables:
            cur.execute(sql.SQL("SELECT * FROM {} ORDER BY id").format(sql.Identifier(table)))
            out[table] = cur.fetchall()
    return out


def _canonical(value: Any) -> str:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, datetime):
        # Same instant, same text: Postgres may hand back a different UTC offset.
        return value.astimezone(UTC).isoformat()
    raise TypeError(f"no canonical form for {type(value).__name__}: {value!r}")


def canonical_hash(dataset: Dataset, tables: tuple[str, ...] = TABLES) -> str:
    """SHA-256 over every row: tables by name, rows by id, keys sorted, values as fixed text."""
    digest = hashlib.sha256()
    for table in sorted(tables):
        for row in sorted(dataset[table], key=lambda r: r["id"]):
            line = json.dumps([table, row], sort_keys=True, default=_canonical, ensure_ascii=False)
            digest.update(line.encode())
            digest.update(b"\n")
    return digest.hexdigest()
