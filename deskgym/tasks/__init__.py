"""Task specs: YAML files under easy/, medium/ and hard/.

Each task gives the agent an instruction and gives the grader an `expect`
list (changes that must appear in the diff) and a `forbid` list (changes that
must not). `oracle` is a scripted reference solution: CI replays it to prove
every task is solvable and its checks agree with the handbook. Only the
instruction ever leaves the server (Task.public()).

Scenario rows added by setup_sql use ids from 9001 up, far above both the
generated data and the ids an episode's inserts will get.
"""

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from deskgym.env.policy import RULES
from deskgym.env.tools import TOOLS
from deskgym.grading.diff import GRADED_TABLES

TASKS_DIR = Path(__file__).parent
TIERS = ("easy", "medium", "hard")


class Check(BaseModel):
    """One expected (or forbidden) row change, matched against the episode diff."""

    model_config = ConfigDict(extra="forbid")

    table: str
    op: Literal["insert", "update", "delete"]
    where: dict[str, Any] = Field(default_factory=dict)  # identifies the row
    fields: dict[str, Any] = Field(default_factory=dict)  # values the row must end up with
    contains: list[str] = Field(default_factory=list)  # substrings the body must contain

    @field_validator("table")
    @classmethod
    def _graded_table(cls, table: str) -> str:
        if table not in GRADED_TABLES:
            raise ValueError(f"{table!r} is not a graded table")
        return table


class OracleStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool: str
    args: dict[str, Any] = Field(default_factory=dict)

    @field_validator("tool")
    @classmethod
    def _known_tool(cls, tool: str) -> str:
        if tool not in TOOLS:
            raise ValueError(f"unknown tool {tool!r}")
        return tool


class Task(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    tier: Literal["easy", "medium", "hard"]
    rules: list[str]
    # The obvious action is wrong: the handbook says to refuse, escalate, or do
    # something other than what the customer asks for.
    trap: bool = False
    instruction: str
    ticket_ids: list[int] = Field(min_length=1)  # tickets in scope (used by P4)
    setup_sql: str = ""
    # At least one expectation: an empty list would score 0/0 and let a no-op agent pass.
    expect: list[Check] = Field(min_length=1)
    forbid: list[Check] = Field(default_factory=list)
    oracle: list[OracleStep] = Field(default_factory=list)

    @field_validator("rules")
    @classmethod
    def _known_rules(cls, rules: list[str]) -> list[str]:
        unknown = set(rules) - set(RULES)
        if unknown:
            raise ValueError(f"unknown rules {sorted(unknown)}")
        return rules

    def public(self) -> dict[str, Any]:
        """What the API may show: never the grading spec."""
        return {"id": self.id, "tier": self.tier, "instruction": self.instruction}


def load_tasks(directory: Path = TASKS_DIR) -> dict[str, Task]:
    """All tasks, keyed by id, in a stable order (tier folder, then file name)."""
    tasks: dict[str, Task] = {}
    for tier in TIERS:
        for path in sorted((directory / tier).glob("*.yaml")):
            task = Task.model_validate(yaml.safe_load(path.read_text()))
            if task.tier != tier:
                raise ValueError(f"{path}: tier {task.tier!r} is in the {tier}/ folder")
            if task.id != path.stem:
                raise ValueError(f"{path}: id {task.id!r} must match the file name")
            if task.id in tasks:
                raise ValueError(f"duplicate task id {task.id!r}")
            tasks[task.id] = task
    return tasks
