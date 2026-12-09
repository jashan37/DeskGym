"""Checks that the configured Postgres server is reachable and is version 16.

This test fails instead of skipping when Postgres is down. A skip would let
CI go green without testing anything if the service container were broken.
Locally, run `docker compose up -d --wait` first.
"""

import psycopg

from deskgym import config


def test_postgres_16_is_reachable() -> None:
    with psycopg.connect(config.conninfo(config.ADMIN_DB)) as conn:
        assert conn.info.server_version // 10000 == 16
