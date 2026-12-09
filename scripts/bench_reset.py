"""Reset cost: clone the template database vs regenerate the data from scratch.

    uv run python scripts/bench_reset.py               # 20 resets each -> reports/bench_reset.json

A "reset" is what an episode needs before its first step: a new database
holding the full seed-42 data.
  * template clone: CREATE DATABASE ... TEMPLATE deskgym_template (what episodes use)
  * re-seed: generate in Python, validate, create the database, apply the schema
    and COPY every table in (datagen.generate.build)
The two are interleaved so that any drift (caches, other load on the machine)
hits both equally. One untimed warm-up run of each comes first.
"""

import argparse
import json
import os
import platform
import time
import uuid
from collections.abc import Callable

import numpy as np

from deskgym import config
from deskgym.datagen.generate import build
from deskgym.db import admin
from deskgym.env.episodes import clone


def timed_ms(action: Callable[[], object]) -> float:
    started = time.perf_counter()
    action()
    return (time.perf_counter() - started) * 1000


def summary(samples: list[float]) -> dict[str, float]:
    return {
        "median": round(float(np.median(samples)), 1),
        "p95": round(float(np.percentile(samples, 95)), 1),
        "min": round(min(samples), 1),
        "max": round(max(samples), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--out", default=str(config.REPORTS_DIR / "bench_reset.json"))
    args = parser.parse_args()

    if config.TEMPLATE_DB not in admin.list_databases(config.TEMPLATE_DB):
        raise SystemExit("no template database: run `uv run python -m deskgym.datagen.generate`")

    samples: dict[str, list[float]] = {"template_clone": [], "reseed": []}
    for run in range(args.runs + 1):  # run 0 is the warm-up
        name = f"bench_{uuid.uuid4().hex[:8]}"
        clone_ms = timed_ms(lambda n=name: clone(n, config.TEMPLATE_DB))
        admin.drop_database(name)
        reseed_ms = timed_ms(lambda n=name: build(config.SEED, n))
        admin.drop_database(name)
        if run > 0:
            samples["template_clone"].append(clone_ms)
            samples["reseed"].append(reseed_ms)
        print(f"run {run:2d}: clone {clone_ms:7.1f} ms   re-seed {reseed_ms:7.1f} ms")

    with admin.connect(config.ADMIN_DB) as conn:
        pg_version = conn.execute("SHOW server_version").fetchone()[0]
    clone_stats, reseed_stats = summary(samples["template_clone"]), summary(samples["reseed"])
    report = {
        "command": f"uv run python scripts/bench_reset.py --runs {args.runs}",
        "runs": args.runs,
        "warmup_runs": 1,
        "template_clone_ms": clone_stats,
        "reseed_ms": reseed_stats,
        "median_speedup": round(reseed_stats["median"] / clone_stats["median"], 1),
        "environment": {
            "postgres": pg_version,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
        "samples_ms": {k: [round(v, 1) for v in vs] for k, vs in samples.items()},
    }
    with open(args.out, "w") as f:
        f.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("template_clone_ms", "reseed_ms", "median_speedup")}))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
