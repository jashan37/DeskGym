"""Episode lifecycle: every episode gets a private database cloned from the template.

    uv run python -m deskgym.env.episodes cleanup    # drop orphaned ep_* databases

CREATE DATABASE ... TEMPLATE copies the template's files, which is far faster
than regenerating and reloading the data (scripts/bench_reset.py measures how
much faster). Each episode then writes to its own copy, so episodes can run
in parallel without seeing each other.
"""

import argparse
import contextlib
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from deskgym import config
from deskgym.db import admin
from deskgym.env.policy import check_soft_rules
from deskgym.env.tools import call_tool
from deskgym.grading.diff import Snapshot, diff, take_snapshot
from deskgym.tasks import Task

CLONE_ATTEMPTS = 3


class EpisodeError(Exception):
    """Base class for errors the API turns into HTTP status codes."""


class UnknownTask(EpisodeError):
    pass


class UnknownEpisode(EpisodeError):
    pass


class EpisodeOver(EpisodeError):
    pass


@dataclass
class Episode:
    id: str
    task: Task
    db_name: str
    conn: psycopg.Connection | None
    before: Snapshot
    steps: int = 0
    done: bool = False
    result: dict[str, Any] | None = None
    trajectory: list[dict[str, Any]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)  # one step at a time


def clone(name: str, template: str) -> None:
    """Copy `template` into a new database `name`.

    Postgres refuses to copy a database while anyone else is connected to it
    ("source database is being accessed by other users"), because it needs a
    consistent set of files, and it waits ~5 s before giving up. Episodes never
    connect to the template, so any session there is a stray (a psql window, a
    crashed script). End strays first, then copy; retry if one sneaks back in.
    """
    for attempt in range(1, CLONE_ATTEMPTS + 1):
        admin.terminate_connections(template)
        try:
            admin.create_database(name, template=template)
            return
        except psycopg.errors.ObjectInUse:
            if attempt == CLONE_ATTEMPTS:
                raise


def cleanup_orphans(keep: set[str] | None = None) -> list[str]:
    """Drop ep_* databases left behind by crashed runs. Returns the names dropped."""
    keep = keep or set()
    dropped = []
    for name in admin.list_databases(config.EPISODE_DB_PREFIX):
        if name not in keep:
            admin.drop_database(name)
            dropped.append(name)
    return dropped


class EpisodeManager:
    """Holds the live episodes of one server process."""

    def __init__(
        self,
        tasks: dict[str, Task],
        template_db: str = config.TEMPLATE_DB,
        max_steps: int = config.MAX_STEPS,
    ) -> None:
        self.tasks = tasks
        self.template_db = template_db
        self.max_steps = max_steps
        self._episodes: dict[str, Episode] = {}
        self._lock = threading.Lock()  # guards the dict, not the episodes

    # --- lifecycle -------------------------------------------------------------------
    def start(self, task_id: str) -> Episode:
        task = self.tasks.get(task_id)
        if task is None:
            raise UnknownTask(f"no task {task_id!r}")
        episode_id = uuid.uuid4().hex[:8]
        db_name = f"{config.EPISODE_DB_PREFIX}{episode_id}"
        clone(db_name, self.template_db)
        try:
            conn = admin.connect(db_name, autocommit=True)
            if task.setup_sql.strip():
                with conn.transaction():
                    conn.execute(task.setup_sql)
            # Snapshot after setup_sql, so the scenario rows are not graded as agent work.
            before = take_snapshot(conn)
        except Exception:
            admin.drop_database(db_name)
            raise
        episode = Episode(episode_id, task, db_name, conn, before)
        with self._lock:
            self._episodes[episode_id] = episode
        return episode

    def get(self, episode_id: str) -> Episode:
        with self._lock:
            episode = self._episodes.get(episode_id)
        if episode is None:
            raise UnknownEpisode(f"no episode {episode_id!r}")
        return episode

    def step(self, episode_id: str, tool: str, args: Any) -> dict[str, Any]:
        episode = self.get(episode_id)
        with episode.lock:
            if episode.done:
                raise EpisodeOver(f"episode {episode_id} is over; read /finish for the result")
            assert episode.conn is not None
            episode.steps += 1  # failed calls count too
            observation = call_tool(episode.conn, tool, args)
            episode.conn.execute(
                "INSERT INTO tool_calls (episode_id, step, tool, args, result, created_at) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                (episode.id, episode.steps, tool, Jsonb(args), Jsonb(observation), config.SIM_NOW),
            )
            if tool == "finish" and "error" not in observation:
                self._close(episode, ended_by="finish")
            elif episode.steps >= self.max_steps:
                self._close(episode, ended_by="step_limit")
            return {"observation": observation, "step": episode.steps, "done": episode.done}

    def finish(self, episode_id: str, summary: str = "") -> dict[str, Any]:
        """End the episode (if the agent hasn't) and return its result. Safe to call twice."""
        episode = self.get(episode_id)
        # Ending via the finish tool keeps one code path: it is logged as a step too.
        # EpisodeOver means it already ended (finish tool or step limit).
        with contextlib.suppress(EpisodeOver):
            self.step(episode_id, "finish", {"summary": summary[:4000]})
        assert episode.result is not None
        return episode.result

    def trajectory(self, episode_id: str) -> dict[str, Any]:
        episode = self.get(episode_id)
        with episode.lock:
            steps = episode.trajectory if episode.done else self._read_log(episode)
            return {
                "episode_id": episode.id,
                "task_id": episode.task.id,
                "done": episode.done,
                "steps": steps,
                "result": episode.result,
            }

    def close_all(self) -> None:
        """Drop the databases of unfinished episodes (server shutdown)."""
        with self._lock:
            episodes = list(self._episodes.values())
        for episode in episodes:
            with episode.lock:
                if not episode.done:
                    self._drop(episode)

    # --- internals ---------------------------------------------------------------------
    def _close(self, episode: Episode, ended_by: str) -> None:
        """Diff, check rules, keep the audit log, then drop the episode database."""
        assert episode.conn is not None
        try:
            after = take_snapshot(episode.conn)
            changes = diff(episode.before, after)
            violations = check_soft_rules(changes, after, episode.task.ticket_ids)
            episode.trajectory = self._read_log(episode)
        finally:
            self._drop(episode)
        episode.result = {
            "episode_id": episode.id,
            "task_id": episode.task.id,
            "ended_by": ended_by,
            "steps": episode.steps,
            # The grader (score, passed, per-check results) is added in Phase 4.
            "score": None,
            "passed": None,
            "checks": [],
            "violations": [v.to_dict() for v in violations],
            "changes": [c.to_dict() for c in changes],
        }

    def _drop(self, episode: Episode) -> None:
        if episode.conn is not None:
            episode.conn.close()
            episode.conn = None
        admin.drop_database(episode.db_name)
        episode.done = True

    @staticmethod
    def _read_log(episode: Episode) -> list[dict[str, Any]]:
        assert episode.conn is not None
        with episode.conn.cursor(row_factory=dict_row) as cur:
            return cur.execute(
                "SELECT step, tool, args, result FROM tool_calls ORDER BY step"
            ).fetchall()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Episode database maintenance.")
    parser.add_argument("command", choices=["cleanup"])
    parser.parse_args(argv)
    dropped = cleanup_orphans()
    print(f"dropped {len(dropped)} orphaned episode databases")


if __name__ == "__main__":
    main()
