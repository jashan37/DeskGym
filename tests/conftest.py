import uuid
from collections.abc import Callable, Iterator

import psycopg
import pytest

from deskgym.datagen.generate import build, generate
from deskgym.db import admin
from deskgym.db.tables import Dataset


def _scratch_name() -> str:
    return f"deskgym_test_{uuid.uuid4().hex[:8]}"


@pytest.fixture
def make_scratch_db() -> Iterator[Callable[[], str]]:
    """Factory for empty throwaway databases. All are dropped after the test, even on failure."""
    names: list[str] = []

    def make() -> str:
        name = _scratch_name()
        admin.create_database(name)
        names.append(name)
        return name

    yield make
    for name in names:
        admin.drop_database(name)


@pytest.fixture(scope="session")
def dataset42() -> Dataset:
    """In-memory seed-42 data. Shared, so tests that mutate it must deepcopy first."""
    return generate(42)


@pytest.fixture(scope="session")
def seed42_db() -> Iterator[str]:
    """A database built from seed 42, shared by the whole session. Treat as read-only."""
    name = _scratch_name()
    build(42, name)
    yield name
    admin.drop_database(name)


@pytest.fixture
def db(seed42_db) -> Iterator[psycopg.Connection]:
    """A private, writable copy of the seed-42 database (autocommit, as tools expect)."""
    name = _scratch_name()
    admin.create_database(name, template=seed42_db)
    try:
        with admin.connect(name, autocommit=True) as conn:
            yield conn
    finally:
        admin.drop_database(name)
