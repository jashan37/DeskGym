"""Run the scripted baselines and the oracle on every task.

    uv run python scripts/run_baselines.py     # -> reports/baselines.json, reports/runs/*.jsonl.gz

The target is that no baseline passes more than 5% of tasks: a shortcut that
does better means the tasks reward the shortcut rather than following policy.
"""

import json

from deskgym import config
from deskgym.agents.baselines import BASELINES
from deskgym.agents.oracle import oracle_agent
from deskgym.env.episodes import EpisodeManager
from deskgym.eval.metrics import summarize
from deskgym.eval.runner import run_episode, run_suite, save_runs
from deskgym.tasks import load_tasks

TARGET_MAX_PASS_RATE = 0.05
RUNS_DIR = config.REPORTS_DIR / "runs"


def main() -> None:
    tasks = load_tasks()
    manager = EpisodeManager(tasks)
    summaries = {}
    for name, agent in BASELINES.items():
        records = run_suite(manager, tasks.values(), agent, name, config.SEED)
        save_runs(RUNS_DIR / f"baseline-{name}.jsonl.gz", records)
        summaries[name] = summarize(records)
        print(f"{name:14} passed {summaries[name]['passed']}/{len(records)}")

    oracle = [
        run_episode(manager, task, oracle_agent(task), "oracle", config.SEED)
        for task in tasks.values()
    ]
    save_runs(RUNS_DIR / "oracle.jsonl.gz", oracle)

    report = {
        "command": "uv run python scripts/run_baselines.py",
        "seed": config.SEED,
        "tasks": len(tasks),
        "target": f"each baseline passes at most {TARGET_MAX_PASS_RATE:.0%} of tasks",
        "target_met": all(s["pass_rate"] <= TARGET_MAX_PASS_RATE for s in summaries.values()),
        "baselines": summaries,
        "oracle": summarize(oracle),
    }
    out = config.REPORTS_DIR / "baselines.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"oracle         passed {report['oracle']['passed']}/{len(tasks)}")
    print(f"target met: {report['target_met']}; wrote {out}")


if __name__ == "__main__":
    main()
