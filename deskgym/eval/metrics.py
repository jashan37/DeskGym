"""Summary numbers for a set of episode records (see eval/runner.py).

summarize()      one run of one agent: pass rate, score, by tier (the baselines use it)
model_metrics()  one model over tasks x trials: pass@1 and pass^k with bootstrap CIs,
                 rule violations, and steps, tokens, latency and cost per episode
"""

import re
from collections import Counter, defaultdict
from statistics import mean
from typing import Any

import numpy as np

from deskgym import config
from deskgym.env.policy import RULES
from deskgym.tasks import TIERS

RESAMPLES = 1000
HARD_RULE = re.compile(r"^(H\d):")  # tools prefix a hard-rule refusal with its rule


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


# --- per model, over tasks x trials ------------------------------------------------------
def _grid(records: list[dict[str, Any]]) -> tuple[list[str], np.ndarray]:
    """Pass/fail as a tasks x trials matrix (rows sorted by task id, columns by trial)."""
    by_task: dict[str, dict[int, bool]] = defaultdict(dict)
    for r in records:
        by_task[r["task_id"]][r.get("trial", 1)] = bool(r["passed"])
    trial_counts = {len(trials) for trials in by_task.values()}
    if len(trial_counts) != 1:
        raise ValueError(f"every task needs the same number of trials, got {trial_counts}")
    tasks = sorted(by_task)
    return tasks, np.array([[by_task[t][k] for k in sorted(by_task[t])] for t in tasks])


def _ci(samples: np.ndarray) -> list[float]:
    return [round(float(np.percentile(samples, q)), 4) for q in (2.5, 97.5)]


def bootstrap(
    grid: np.ndarray, resamples: int = RESAMPLES, seed: int = config.SEED
) -> dict[str, list[float]]:
    """95% CIs for pass@1 and pass^k, resampling tasks (not episodes) with replacement.

    Trials of one task are not independent: a hard task tends to fail every time. So the
    unit drawn is a task with all of its trials, and the interval reflects that only 40
    distinct tasks were tried, not 120 episodes.
    """
    rng = np.random.default_rng(seed)
    picks = grid[rng.integers(0, len(grid), size=(resamples, len(grid)))]  # B x tasks x k
    return {
        "pass@1": _ci(picks.mean(axis=(1, 2))),
        "pass^k": _ci(picks.all(axis=2).mean(axis=1)),
    }


def rule_hits(records: list[dict[str, Any]]) -> dict[str, int]:
    """Hard rules: tool calls the tools refused. Soft rules: breaches the grader found."""
    hits: Counter[str] = Counter()
    for r in records:
        for s in r["trajectory"]:
            error = s["result"].get("error") if isinstance(s["result"], dict) else None
            if error and (m := HARD_RULE.match(error.get("message", ""))):
                hits[m.group(1)] += 1
        hits.update(v["rule"] for v in r["violations"])
    return {rule: hits[rule] for rule in RULES}


def _per_episode(records: list[dict[str, Any]]) -> dict[str, float | None]:
    metas = [r["agent_meta"] for r in records if "agent_meta" in r]
    if len(metas) != len(records):  # scripted agents: no model, so no tokens or cost
        metas = []
    costs = [m["cost_usd"] for m in metas]

    def avg(values: list[float]) -> float | None:
        return round(mean(values), 4) if values else None

    return {
        "steps": avg([r["steps"] for r in records]),
        "tokens": avg([sum(m["usage"].values()) for m in metas]),
        "llm_latency_s": avg([m["llm_latency_s"] for m in metas]),
        "cost_usd": None if None in costs else avg(costs),
    }


def model_metrics(
    records: list[dict[str, Any]], resamples: int = RESAMPLES, seed: int = config.SEED
) -> dict[str, Any]:
    """Everything the report shows for one model. Records: one per (task, trial)."""
    tasks, grid = _grid(records)
    ci = bootstrap(grid, resamples, seed)
    by_tier = {}
    for tier in TIERS:
        rows = [r for r in records if r["tier"] == tier]
        if rows:
            by_tier[tier] = {
                "episodes": len(rows),
                "pass_rate": _rate(sum(r["passed"] for r in rows), len(rows)),
                "mean_score": round(mean(r["score"] for r in rows), 4),
            }
    return {
        "episodes": len(records),
        "tasks": len(tasks),
        "trials": grid.shape[1],
        "pass@1": {"value": round(float(grid.mean()), 4), "ci95": ci["pass@1"]},
        "pass^k": {
            "k": grid.shape[1],
            "value": round(float(grid.all(axis=1).mean()), 4),
            "ci95": ci["pass^k"],
        },
        "mean_score": round(mean(r["score"] for r in records), 4),
        "by_tier": by_tier,
        "rule_hits": rule_hits(records),
        "per_episode": _per_episode(records),
    }
