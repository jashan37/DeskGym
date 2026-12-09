"""One place for simulated time, seeds, database settings and episode limits.

Environment, rule and grader code reads time from SIM_NOW, never from the wall
clock. A task like "refund within 30 days of delivery" then has the same answer
on every run and every machine. tests/test_no_wall_clock.py enforces this.
"""

import os
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

from psycopg.conninfo import make_conninfo

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = REPO_ROOT / "reports"  # every README number comes from a file here

# --- Simulation clock -------------------------------------------------------
# A fixed offset instead of a tz database zone: India has no DST, and a fixed
# offset keeps the value identical across OS tz-data versions.
IST = timezone(timedelta(hours=5, minutes=30), name="IST")
SIM_NOW = datetime(2026, 11, 30, 12, 0, 0, tzinfo=IST)


def calendar_days(earlier: datetime, later: datetime = SIM_NOW) -> int:
    """Whole calendar days from `earlier` to `later`, counted on the IST calendar.

    Tools (days_since_delivery) and policy checks (30-day windows) both use this,
    so "day 30" means the same thing to the agent and to the grader.
    """
    return (later.astimezone(IST).date() - earlier.astimezone(IST).date()).days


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


def conninfo(dbname: str) -> str:
    """libpq connection string for `dbname` (make_conninfo quotes special characters)."""
    return make_conninfo(
        host=PG_HOST, port=PG_PORT, user=PG_USER, password=PG_PASSWORD, dbname=dbname
    )


# --- Episode limits ------------------------------------------------------------
MAX_STEPS = 25  # every tool call counts, including failed ones

# --- Business limits -----------------------------------------------------------
# Shared by the data generator (historical rows obey them) and, from Phase 2,
# by the tools (H2) and the policy grader (P1, P3).
REFUND_APPROVAL_LIMIT_INR = Decimal("5000.00")
REFUND_WINDOW_DAYS = 30
COUPON_COOLDOWN_DAYS = 30
# tier -> (max percent, max discount in INR)
COUPON_CAPS = {
    "standard": (10, Decimal("500.00")),
    "gold": (10, Decimal("500.00")),
    "platinum": (20, Decimal("1000.00")),
}
