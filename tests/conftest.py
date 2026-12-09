import uuid
from collections.abc import Callable, Iterator

import pytest

from deskgym.db import admin


@pytest.fixture
def make_scratch_db() -> Iterator[Callable[[], str]]:
    """Factory for empty throwaway databases. All are dropped after the test, even on failure."""
    names: list[str] = []

    def make() -> str:
        name = f"deskgym_test_{uuid.uuid4().hex[:8]}"
        admin.create_database(name)
        names.append(name)
        return name

    yield make
    for name in names:
        admin.drop_database(name)
