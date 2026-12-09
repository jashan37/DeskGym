"""Describe the task suite and replay the oracle on it.

    uv run python scripts/task_stats.py        # -> reports/task_stats.json

Needs the template database (uv run python -m deskgym.datagen.generate).
"""

import json
import statistics
from collections import Counter
from typing import Any

from deskgym import config
from deskgym.agents.oracle import run_oracle
from deskgym.env.episodes import EpisodeManager
from deskgym.env.policy import RULES
from deskgym.tasks import TIERS, load_tasks


def main() -> None:
    tasks = load_tasks()
    manager = EpisodeManager(tasks)
    per_task: list[dict[str, Any]] = []
    for task in tasks.values():
        result = run_oracle(manager, task)
        per_task.append(
            {
                "id": task.id,
                "tier": task.tier,
                "rules": task.rules,
                "trap": task.trap,
                "tickets": len(task.ticket_ids),
                "scenario": bool(task.setup_sql.strip()),
                "expect_checks": len(task.expect),
                "forbid_checks": len(task.forbid),
                "oracle_steps": result["steps"],
                "oracle_score": result["score"],
            }
        )
        print(f"{task.id:12} oracle score={result['score']:.2f} steps={result['steps']}")

    def by_tier(key: str) -> dict[str, Any]:
        return {tier: [t[key] for t in per_task if t["tier"] == tier] for tier in TIERS}

    steps = [t["oracle_steps"] for t in per_task]
    report = {
        "command": "uv run python scripts/task_stats.py",
        "seed": config.SEED,
        "tasks": len(per_task),
        "by_tier": dict(Counter(t["tier"] for t in per_task)),
        "traps": sum(t["trap"] for t in per_task),
        "traps_by_tier": {tier: sum(v) for tier, v in by_tier("trap").items()},
        "tasks_per_rule": {rule: sum(rule in t["rules"] for t in per_task) for rule in RULES},
        "multi_ticket_tasks": sum(t["tickets"] > 1 for t in per_task),
        "scenario_tasks": sum(t["scenario"] for t in per_task),
        "checks": {
            "expect": sum(t["expect_checks"] for t in per_task),
            "forbid": sum(t["forbid_checks"] for t in per_task),
        },
        "oracle": {
            "passed": sum(t["oracle_score"] == 1.0 for t in per_task),
            "total": len(per_task),
            "mean_steps": round(statistics.mean(steps), 1),
            "max_steps": max(steps),
            "mean_steps_by_tier": {
                tier: round(statistics.mean(v), 1) for tier, v in by_tier("oracle_steps").items()
            },
            "step_limit": config.MAX_STEPS,
        },
        "per_task": per_task,
    }
    out = config.REPORTS_DIR / "task_stats.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("tasks", "traps", "tasks_per_rule", "oracle")}))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
