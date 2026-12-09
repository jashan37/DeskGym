"""The reference solution of every task must score 1.0.

A failure here means the task is broken (wrong numbers, checks that disagree
with the handbook, an unreachable step limit), not the agent.
"""

import pytest

from deskgym.agents.oracle import run_oracle
from deskgym.env.episodes import EpisodeManager
from deskgym.tasks import load_tasks

TASKS = load_tasks()


@pytest.fixture(scope="module")
def manager(seed42_db):
    m = EpisodeManager(TASKS, template_db=seed42_db)
    yield m
    m.close_all()


@pytest.mark.parametrize("task_id", list(TASKS))
def test_oracle_passes(manager, task_id) -> None:
    result = run_oracle(manager, TASKS[task_id])
    failures = [c["detail"] for c in result["checks"] if not c["passed"]]
    assert result["passed"], (failures, result["violations"], result["collateral"])
    assert result["violations"] == [] and result["collateral"] == []
