"""Episode throughput with 1, 4 and 8 episodes running at once.

    uv run python scripts/bench_parallel.py      # -> reports/bench_parallel.json

Each configuration replays the oracle on all 40 tasks from a thread pool,
three times, and keeps the median wall time. Every episode has its own
database, so the oracle must still pass 40/40 in parallel. If it doesn't,
episodes are leaking into each other, and the script fails.

The oracle stands in for an agent with no thinking time, so this measures
the environment's own overhead (clone, setup, tools, diff, drop). A second
part times each stage on its own, 16 databases at 1 and 8 threads, to show
which stage limits scaling.
"""

import argparse
import json
import os
import platform
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

from deskgym import config
from deskgym.agents.oracle import run_oracle
from deskgym.db import admin
from deskgym.env.episodes import EpisodeManager, clone
from deskgym.grading.diff import take_snapshot
from deskgym.tasks import load_tasks

WORKERS = (1, 4, 8)
STAGE_DBS = 16


def stage_costs(workers: int) -> dict[str, float]:
    """Total ms to clone, snapshot and drop STAGE_DBS databases with `workers` threads."""
    names = [f"ep_bench{i:02d}" for i in range(STAGE_DBS)]

    def batch(fn) -> float:
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(fn, names))
        return round((time.perf_counter() - started) * 1000, 1)

    clone_ms = batch(lambda n: clone(n, config.TEMPLATE_DB))
    conns = {n: admin.connect(n, autocommit=True) for n in names}
    snapshot_ms = batch(lambda n: take_snapshot(conns[n]))
    for conn in conns.values():
        conn.close()
    drop_ms = batch(admin.drop_database)
    return {"clone_ms": clone_ms, "snapshot_ms": snapshot_ms, "drop_ms": drop_ms}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    tasks = list(load_tasks().values())
    manager = EpisodeManager({t.id: t for t in tasks})
    for task in tasks[:8]:  # warm-up, untimed
        run_oracle(manager, task)

    results = {}
    for workers in WORKERS:
        walls, latencies = [], []
        for _ in range(args.repeats):

            def timed(task):
                started = time.perf_counter()
                result = run_oracle(manager, task)
                return result["passed"], (time.perf_counter() - started) * 1000

            started = time.perf_counter()
            with ThreadPoolExecutor(max_workers=workers) as pool:
                outcomes = list(pool.map(timed, tasks))
            walls.append(time.perf_counter() - started)
            passed = sum(ok for ok, _ in outcomes)
            if passed != len(tasks):
                raise SystemExit(f"{workers} workers: oracle passed {passed}/{len(tasks)}")
            latencies += [ms for _, ms in outcomes]
        wall = statistics.median(walls)
        results[str(workers)] = {
            "median_wall_s": round(wall, 3),
            "episodes_per_s": round(len(tasks) / wall, 1),
            "median_episode_ms": round(statistics.median(latencies), 1),
            "oracle_passed": f"{len(tasks)}/{len(tasks)} in every repeat",
        }
        print(f"{workers} workers: {results[str(workers)]}")

    stages = {str(w): stage_costs(w) for w in (1, 8)}
    print(f"stage totals for {STAGE_DBS} databases: {stages}")

    base = results["1"]["episodes_per_s"]
    with admin.connect(config.ADMIN_DB) as conn:
        pg_version = conn.execute("SHOW server_version").fetchone()[0]
    report = {
        "command": f"uv run python scripts/bench_parallel.py --repeats {args.repeats}",
        "episodes_per_run": len(tasks),
        "repeats": args.repeats,
        "workers": results,
        "speedup_vs_1": {w: round(r["episodes_per_s"] / base, 2) for w, r in results.items()},
        "stage_totals": {"databases": STAGE_DBS, "threads": stages},
        "stage_speedup_8_vs_1": {k: round(stages["1"][k] / stages["8"][k], 2) for k in stages["1"]},
        "environment": {
            "postgres": pg_version,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
    }
    out = config.REPORTS_DIR / "bench_parallel.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"speedup: {report['speedup_vs_1']}; wrote {out}")


if __name__ == "__main__":
    main()
