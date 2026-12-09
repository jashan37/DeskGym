"""One place for simulated time, seeds, database settings and episode limits.

Environment, rule and grader code reads time from SIM_NOW, never from the wall
clock. A task like "refund within 30 days of delivery" then has the same answer
on every run and every machine. tests/test_no_wall_clock.py enforces this.
"""

import os
from datetime import datetime, timedelta, timezone

from sqlalchemy.engine import URL

# --- Simulation clock -------------------------------------------------------
# A fixed offset instead of a tz database zone: India has no DST, and a fixed
# offset keeps the value identical across OS tz-data versions.
IST = timezone(timedelta(hours=5, minutes=30), name="IST")
SIM_NOW = datetime(2026, 11, 30, 12, 0, 0, tzinfo=IST)

# --- Randomness --------------------------------------------------------------
SEED = 42


# --- Database ----------------------------------------------------------------
def _env(name: str, default: str) -> str:
    # An empty value (e.g. copied straight from .env.example) means "use the default".
    return os.environ.get(name) or default


# Standard libpq names, so `psql` with the same environment hits the same server.
# Default port 5433 matches docker-compose.yml and avoids a local Postgres on 5432.
PG_HOST = _env("PGHOST", "localhost")
PG_PORT = int(_env("PGPORT", "5433"))
PG_USER = _env("PGUSER", "deskgym")
PG_PASSWORD = _env("PGPASSWORD", "deskgym")

# CREATE/DROP DATABASE cannot run while connected to the target database, so
# admin work goes through the always-present `postgres` database.
ADMIN_DB = "postgres"
TEMPLATE_DB = "deskgym_template"
EPISODE_DB_PREFIX = "ep_"


def db_url(dbname: str) -> URL:
    """SQLAlchemy URL for `dbname` on the configured server (password safely escaped)."""
    return URL.create(
        drivername="postgresql+psycopg",
        username=PG_USER,
        password=PG_PASSWORD,
        host=PG_HOST,
        port=PG_PORT,
        database=dbname,
    )


# --- Episode limits ------------------------------------------------------------
MAX_STEPS = 25  # every tool call counts, including failed ones
