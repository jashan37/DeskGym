"""Run an agent over tasks and keep every episode.

An agent is a function `agent(instruction, step, rng) -> summary`. It calls
`step(tool, args)` for each action and gets {"observation", "step", "done"}
back, exactly what the HTTP API returns. Baselines, the oracle and the LLM
agent all run through run_episode, so they are graded and logged the same way.

Runs are saved as gzipped JSON lines, one episode per line, with everything
needed to re-grade offline: the diff, violations and the full trajectory.
"""

import gzip
import io
import json
import random
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from deskgym.env.episodes import EpisodeManager, EpisodeOver
from deskgym.tasks import Task

StepFn = Callable[[str, Any], dict[str, Any]]
Agent = Callable[[str, StepFn, random.Random], str]


def task_rng(seed: int, task_id: str) -> random.Random:
    # Seeding with a string hashes it with SHA-512, not hash(), so this does not
    # depend on PYTHONHASHSEED: the same seed gives the same run in every process.
    return random.Random(f"{seed}:{task_id}")


def run_episode(
    manager: EpisodeManager, task: Task, agent: Agent, agent_name: str, seed: int
) -> dict[str, Any]:
    episode = manager.start(task.id)

    def step(tool: str, args: Any) -> dict[str, Any]:
        return manager.step(episode.id, tool, args)

    summary = ""
    try:
        summary = agent(task.instruction, step, task_rng(seed, task.id)) or ""
    except EpisodeOver:
        pass  # the agent stepped past the limit; the episode already ended and was graded
    finally:
        result = manager.finish(episode.id, summary)
    return {
        "agent": agent_name,
        "seed": seed,
        "task_id": task.id,
        "tier": task.tier,
        "trap": task.trap,
        "rules": task.rules,
        **{k: v for k, v in result.items() if k not in ("episode_id", "task_id")},
        "trajectory": manager.trajectory(episode.id)["steps"],
    }


def run_suite(
    manager: EpisodeManager, tasks: Iterable[Task], agent: Agent, agent_name: str, seed: int
) -> list[dict[str, Any]]:
    return [run_episode(manager, task, agent, agent_name, seed) for task in tasks]


def save_runs(path: Path, records: list[dict[str, Any]]) -> None:
    """Byte-for-byte reproducible: gzip's timestamp is fixed at 0."""
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0) as gz:
        for record in records:
            gz.write((json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n").encode())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buffer.getvalue())


def load_runs(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]
