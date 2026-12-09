"""Summary numbers for a set of episode records (see eval/runner.py)."""

from statistics import mean
from typing import Any

from deskgym.tasks import TIERS


def _rate(passed: int, total: int) -> float:
    return round(passed / total, 4) if total else 0.0


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    def block(rows: list[dict[str, Any]]) -> dict[str, Any]:
        passed = sum(r["passed"] for r in rows)
        return {
            "passed": passed,
            "total": len(rows),
            "pass_rate": _rate(passed, len(rows)),
            "mean_score": round(mean(r["score"] for r in rows), 4) if rows else 0.0,
        }

    calls = [s for r in records for s in r["trajectory"]]
    errors = sum("error" in s["result"] for s in calls)
    return {
        **block(records),
        "by_tier": {t: block([r for r in records if r["tier"] == t]) for t in TIERS},
        "traps": block([r for r in records if r["trap"]]),
        "mean_steps": round(mean(r["steps"] for r in records), 2),
        "tool_error_rate": _rate(errors, len(calls)),
        "passed_tasks": [r["task_id"] for r in records if r["passed"]],
    }
