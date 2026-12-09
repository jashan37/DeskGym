"""Connections and database lifecycle: create, drop, apply the schema."""

from pathlib import Path

import psycopg
from psycopg import sql

from deskgym import config

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def connect(dbname: str, *, autocommit: bool = False) -> psycopg.Connection:
    return psycopg.connect(config.conninfo(dbname), autocommit=autocommit)


def create_database(name: str) -> None:
    # CREATE DATABASE cannot run inside a transaction, hence autocommit.
    with connect(config.ADMIN_DB, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))


def drop_database(name: str) -> None:
    # WITH (FORCE) ends leftover sessions (e.g. from a crashed test) instead of failing.
    with connect(config.ADMIN_DB, autocommit=True) as conn:
        conn.execute(
            sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))
        )


def apply_schema(conn: psycopg.Connection) -> None:
    # No parameters, so psycopg sends the whole multi-statement script in one round trip.
    conn.execute(SCHEMA_PATH.read_text())
