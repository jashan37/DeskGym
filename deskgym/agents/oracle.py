"""Scripted reference agent: replays each task's `oracle` steps.

    uv run python -m deskgym.agents.oracle            # every task; exits 1 unless all pass
    uv run python -m deskgym.agents.oracle hard-005   # one task, printing each step

The oracle is not an AI agent. It is the answer key that proves each task can
be solved inside the step limit and that its checks agree with the handbook.
If it scores below 100%, the task (not the agent) is wrong.
"""

import argparse
import json
import sys
from random import Random
from typing import Any

from deskgym.env.episodes import EpisodeManager
from deskgym.eval.runner import Agent, StepFn
from deskgym.tasks import Task, load_tasks


class OracleError(Exception):
    """An oracle step failed: the task's reference solution is broken."""


def run_oracle(manager: EpisodeManager, task: Task, verbose: bool = False) -> dict[str, Any]:
    if not task.oracle:
        raise OracleError(f"{task.id} has no oracle steps")
    episode = manager.start(task.id)
    try:
        for step in task.oracle:
            out = manager.step(episode.id, step.tool, step.args)
            if verbose:
                print(f"{out['step']:2d} {step.tool} {json.dumps(step.args)}")
                print("   ->", json.dumps(out["observation"], ensure_ascii=False)[:400])
            if "error" in out["observation"]:
                raise OracleError(
                    f"{task.id} step {out['step']} ({step.tool}): {out['observation']}"
                )
            if out["done"]:
                break
    finally:
        result = manager.finish(episode.id, "oracle")  # drops the database even on errors
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay the reference solution of each task.")
    parser.add_argument("task_ids", nargs="*", help="default: every task")
    args = parser.parse_args(argv)

    tasks = load_tasks()
    manager = EpisodeManager(tasks)
    failed = 0
    for task_id in args.task_ids or list(tasks):
        result = run_oracle(manager, tasks[task_id], verbose=bool(args.task_ids))
        failed += not result["passed"]
        print(f"{task_id:12} score={result['score']:.2f} steps={result['steps']}")
        for check in result["checks"]:
            if not check["passed"]:
                print(f"   FAIL {check['kind']} {check['index']}: {check['detail']}")
        for item in result["violations"] + result["collateral"]:
            print(f"   {item}")
    print(f"{len(args.task_ids or tasks) - failed}/{len(args.task_ids or tasks)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())


def oracle_agent(task: Task) -> Agent:
    """The oracle in the common agent interface, so it can be run and saved like any agent."""

    def agent(instruction: str, step: StepFn, rng: Random) -> str:
        for oracle_step in task.oracle:
            if step(oracle_step.tool, oracle_step.args)["done"]:
                break
        return "oracle"

    return agent
