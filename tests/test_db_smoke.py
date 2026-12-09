"""Checks that the configured Postgres server is reachable and is version 16.

This test fails instead of skipping when Postgres is down. A skip would let
CI go green without testing anything if the service container were broken.
Locally, run `docker compose up -d --wait` first.
"""

from sqlalchemy import create_engine, text

from deskgym import config


def test_postgres_16_is_reachable() -> None:
    engine = create_engine(config.db_url(config.ADMIN_DB))
    try:
        with engine.connect() as conn:
            version_num = conn.execute(text("SHOW server_version_num")).scalar_one()
    finally:
        engine.dispose()
    assert int(version_num) // 10000 == 16
