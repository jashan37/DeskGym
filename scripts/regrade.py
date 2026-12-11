"""Re-grade every saved run with the current grader, from the diffs in its log.

    uv run python scripts/regrade.py   # rewrites reports/runs/*.jsonl.gz where a grade changed

Run it after a grader fix, so stored results follow the grader instead of the code that
was live when they ran. Episodes whose grade changes keep their first grade under
"regraded". A local, uncompressed log of a resumable LLM run (<run>.jsonl) is re-graded
too; otherwise resuming would write the old grades back into the .gz.
"""

import json

from deskgym import config
from deskgym.eval.run_eval import read_log
from deskgym.eval.runner import load_runs, regrade, save_runs
from deskgym.tasks import load_tasks


def main() -> None:
    tasks = load_tasks()
    for path in sorted((config.REPORTS_DIR / "runs").glob("*.jsonl.gz")):
        records = load_runs(path)
        changed = [r for r in records if regrade(r, tasks[r["task_id"]])]
        if changed:
            save_runs(path, records)
        for r in changed:
            print(
                f"{path.name}: {r['agent']} {r['task_id']} trial {r.get('trial', 1)}: "
                f"{r['regraded']['score']} -> {r['score']}"
            )
        twin = path.with_suffix("")  # llm-all.jsonl.gz -> llm-all.jsonl
        if twin.exists():
            lines = read_log(twin)  # skips a line cut short by a killed run
            for r in lines:
                regrade(r, tasks[r["task_id"]])
            twin.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in lines))
        print(f"{path.name}: {len(changed)} of {len(records)} episodes changed")


if __name__ == "__main__":
    main()
