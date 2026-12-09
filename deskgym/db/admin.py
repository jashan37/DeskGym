"""Connections and database lifecycle: create, drop, apply the schema."""

from pathlib import Path

import psycopg
from psycopg import sql

from deskgym import config

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def connect(dbname: str, *, autocommit: bool = False) -> psycopg.Connection:
    return psycopg.connect(config.conninfo(dbname), autocommit=autocommit)


def create_database(name: str, template: str | None = None) -> None:
    """Create an empty database, or a file-level copy of `template` (fast: no re-insert)."""
    query = sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name))
    if template is not None:
        query += sql.SQL(" TEMPLATE {}").format(sql.Identifier(template))
    # CREATE DATABASE cannot run inside a transaction, hence autocommit.
    with connect(config.ADMIN_DB, autocommit=True) as conn:
        conn.execute(query)


def drop_database(name: str) -> None:
    # WITH (FORCE) ends leftover sessions (e.g. from a crashed test) instead of failing.
    with connect(config.ADMIN_DB, autocommit=True) as conn:
        conn.execute(
            sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))
        )


def terminate_connections(name: str) -> int:
    """End every other session connected to `name`. Returns how many were ended."""
    with connect(config.ADMIN_DB, autocommit=True) as conn:
        rows = conn.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            "WHERE datname = %s AND pid <> pg_backend_pid()",
            (name,),
        ).fetchall()
    return len(rows)


def list_databases(prefix: str) -> list[str]:
    with connect(config.ADMIN_DB, autocommit=True) as conn:
        rows = conn.execute(
            "SELECT datname FROM pg_database WHERE starts_with(datname, %s) ORDER BY datname",
            (prefix,),
        ).fetchall()
    return [name for (name,) in rows]


def apply_schema(conn: psycopg.Connection) -> None:
    # No parameters, so psycopg sends the whole multi-statement script in one round trip.
    conn.execute(SCHEMA_PATH.read_text())
