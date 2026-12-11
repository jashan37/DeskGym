"""Re-grade saved runs with one grader layer switched off at a time.

    uv run python scripts/ablation.py   # baseline and oracle runs -> reports/ablation.json

Every variant is a relaxation of the full grader, so pass counts can only
rise. How far they rise for the shortcut baselines shows what each layer
keeps out. The full grader is re-run first and must reproduce every stored
score exactly, which also proves the saved runs can be re-graded offline.
"""

import json

from deskgym import config
from deskgym.env.policy import Violation
from deskgym.eval.runner import load_runs
from deskgym.grading.diff import Change
from deskgym.grading.grader import grade
from deskgym.tasks import load_tasks

VARIANTS = {
    "full": {},
    "no_reply_text": {"reply_text": False},
    "no_forbid": {"forbid": False},
    "no_soft_rules": {"soft_rules": False},
    "no_collateral": {"collateral_penalty": False},
    "diff_only": {
        "reply_text": False,
        "forbid": False,
        "soft_rules": False,
        "collateral_penalty": False,
    },
}


def main() -> None:
    tasks = load_tasks()
    # The scripted agents' runs: one agent per file, one trial per task. LLM run logs hold
    # several models and trials, so they are left to eval/report.py.
    runs = config.REPORTS_DIR / "runs"
    paths = [*sorted(runs.glob("baseline-*.jsonl.gz")), runs / "oracle.jsonl.gz"]
    results = {}
    for path in paths:
        records = load_runs(path)
        agent = records[0]["agent"]
        by_variant = {}
        for variant, flags in VARIANTS.items():
            scores = []
            for r in records:
                changes = [Change.from_dict(c) for c in r["changes"]]
                violations = [Violation(**v) for v in r["violations"]]
                score = grade(tasks[r["task_id"]], changes, violations, **flags)["score"]
                if variant == "full" and score != r["score"]:
                    raise SystemExit(
                        f"{path.name} {r['task_id']}: re-grade {score} != {r['score']}"
                    )
                scores.append(score)
            by_variant[variant] = {
                "passed": sum(s == 1.0 for s in scores),
                "mean_score": round(sum(scores) / len(scores), 4),
            }
        results[agent] = {"runs": path.name, "episodes": len(records), "variants": by_variant}
        row = " ".join(f"{v}={by_variant[v]['passed']:>2}" for v in VARIANTS)
        print(f"{agent:14} {row}")

    report = {
        "command": "uv run python scripts/ablation.py",
        "variants": VARIANTS,
        "regrade_matches_live_scores": True,  # main() exits before this point otherwise
        "agents": results,
    }
    out = config.REPORTS_DIR / "ablation.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
