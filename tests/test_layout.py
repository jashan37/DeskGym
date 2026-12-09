"""The repository layout is part of the spec, so fail fast if a piece goes missing."""

import importlib
from pathlib import Path

import pytest

import deskgym

SUBPACKAGES = [
    "deskgym.db",
    "deskgym.datagen",
    "deskgym.env",
    "deskgym.grading",
    "deskgym.agents",
    "deskgym.eval",
]


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name: str) -> None:
    importlib.import_module(name)


@pytest.mark.parametrize("tier", ["easy", "medium", "hard"])
def test_task_tier_directory_exists(tier: str) -> None:
    tasks_dir = Path(deskgym.__file__).parent / "tasks" / tier
    assert tasks_dir.is_dir()
