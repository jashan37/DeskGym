"""Run LLM agents on the task suite.

    # Plan and cost estimate only. Spends nothing:
    uv run python -m deskgym.eval.run_eval --models claude-opus-5-5 --tasks pilot
    # The same run for real (paid): add --yes
    uv run --env-file .env python -m deskgym.eval.run_eval --models claude-opus-5-5 \\
        --tasks pilot --yes --max-cost-usd 5
    # Full run: 40 tasks x 3 trials per model, 4 episodes at a time, resumable
    uv run --env-file .env python -m deskgym.eval.run_eval --models a,b,c --trials 3 \\
        --tasks all --concurrency 4 --yes --max-cost-usd 50
    # Free end-to-end check: a mock LLM replays each task's oracle (should pass 40/40)
    uv run python -m deskgym.eval.run_eval --provider mock --models mock-oracle --tasks all --yes

Every finished episode is appended to reports/runs/<run_id>.jsonl as soon as it
ends, so a stopped run resumes where it left off: a (model, task, trial) already
in the log is skipped. A record holds the graded result and every step, each
with its model, task, trial, tool, args, observation (`result`), tokens and
latency. At the end the whole log is rewritten sorted and gzipped
(<run_id>.jsonl.gz): that copy is committed, the .jsonl is not.

Episodes that end in an API error are logged to <run_id>.errors.jsonl instead
and retried on the next run: an outage is not the model's mistake.
"""

import argparse
import json
import random
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from deskgym import config
from deskgym.agents.llm import PRICES_PER_MTOK, LLMClient, MockLLM, Usage, make_client
from deskgym.agents.llm_agent import llm_agent
from deskgym.env.episodes import EpisodeManager
from deskgym.eval.runner import Agent, load_runs, run_episode, save_runs
from deskgym.tasks import Task, load_tasks

RUNS_DIR = config.REPORTS_DIR / "runs"
TIERS = ("easy", "medium", "hard")
PILOT_PER_TIER = {"easy": 2, "medium": 2, "hard": 1}  # the spec's 5-task pilot

# Assumptions for the offline estimate only (used before any pilot exists). The pilot
# replaces them with measured numbers.
CHARS_PER_TOKEN = 3.5  # JSON-heavy text; prose is closer to 4
OUTPUT_PER_CALL = {"low": 300, "high": 1500}  # thinking + tool call, per LLM call
HIGH_PATH_FACTOR = 2.0  # "high": twice the oracle's calls and context


# --- task selection ---------------------------------------------------------------------
def pilot_tasks(tasks: dict[str, Task]) -> list[Task]:
    """2 easy, 2 medium, 1 hard, drawn with the project seed so the pilot never changes."""
    rng = random.Random(config.SEED)
    picked = []
    for tier, n in PILOT_PER_TIER.items():
        ids = sorted(t.id for t in tasks.values() if t.tier == tier)
        picked += sorted(rng.sample(ids, n))
    return [tasks[i] for i in picked]


def select_tasks(tasks: dict[str, Task], spec: str) -> list[Task]:
    if spec == "all":
        return list(tasks.values())
    if spec == "pilot":
        return pilot_tasks(tasks)
    if spec in TIERS:
        return [t for t in tasks.values() if t.tier == spec]
    ids = [i.strip() for i in spec.split(",")]
    unknown = [i for i in ids if i not in tasks]
    if unknown:
        raise SystemExit(f"unknown task ids: {unknown}")
    return [tasks[i] for i in ids]


# --- agents -----------------------------------------------------------------------------
def mock_oracle(task: Task, model: str, **kw: Any) -> MockLLM:
    """A scripted 'model' that makes exactly the oracle's calls, then calls finish."""
    steps = [(s.tool, s.args) for s in task.oracle] + [("finish", {"summary": "Done."})]
    return MockLLM.from_steps(steps, final="Done.", model=model, **kw)


def agent_factory(provider: str, token_budget: int) -> Callable[[str, Task], Agent]:
    clients: dict[str, LLMClient] = {}
    lock = threading.Lock()

    def make(model: str, task: Task) -> Agent:
        if provider == "mock":
            return llm_agent(mock_oracle(task, model), token_budget)
        with lock:  # one client per model, shared by the worker threads
            if model not in clients:
                clients[model] = make_client(provider, model)
        return llm_agent(clients[model], token_budget)

    return make


# --- log --------------------------------------------------------------------------------
def read_log(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text().splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a line cut short by a kill mid-write: that episode is simply rerun
    return records


def key(record: dict[str, Any]) -> tuple[str, str, int]:
    return record["agent"], record["task_id"], record["trial"]


def plan_jobs(
    models: list[str], tasks: list[Task], trials: int, log_path: Path
) -> tuple[list[tuple[str, Task, int]], list[tuple[str, Task, int]]]:
    """All (model, task, trial) jobs, and those not yet in the log (resume)."""
    have = {key(r) for r in read_log(log_path)}
    every = [(m, t, n) for m in models for n in range(1, trials + 1) for t in tasks]
    return every, [j for j in every if (j[0], j[1].id, j[2]) not in have]


def attach_step_usage(record: dict[str, Any]) -> None:
    """Put each LLM call's tokens and latency on the step it produced (see llm_agent)."""
    meta = record["agent_meta"]
    usage = [*meta.pop("step_usage"), meta.pop("final_usage")]
    steps = record["trajectory"]
    if len(usage) > len(steps) and steps:  # a final call with no step after it
        last = usage.pop()
        usage[len(steps) - 1] = {k: usage[len(steps) - 1][k] + v for k, v in last.items()}
    for i, step in enumerate(steps):
        u = usage[i] if i < len(usage) else {k: 0 for k in usage[0]}
        step.update(model=record["agent"], task_id=record["task_id"], trial=record["trial"], **u)


# --- estimate ---------------------------------------------------------------------------
def _usage(record: dict[str, Any]) -> Usage:
    return Usage(**record["agent_meta"]["usage"])


def _scale(u: Usage, factor: float) -> Usage:
    return Usage(*(round(v * factor) for v in vars(u).values()))


def offline_usage(manager: EpisodeManager, tasks: list[Task]) -> dict[str, dict[str, Usage]]:
    """Per task, low/high usage from replaying the oracle through the real loop."""
    out = {}
    for task in tasks:
        mock = mock_oracle(task, "estimate", chars_per_token=CHARS_PER_TOKEN)
        record = run_episode(manager, task, llm_agent(mock), "estimate", config.SEED)
        base, calls = _usage(record), record["agent_meta"]["llm_calls"]
        out[task.id] = {
            "low": base + Usage(output_tokens=calls * OUTPUT_PER_CALL["low"]),
            "high": _scale(base, HIGH_PATH_FACTOR**2)  # more calls, each re-reading more
            + Usage(output_tokens=round(calls * HIGH_PATH_FACTOR) * OUTPUT_PER_CALL["high"]),
        }
    return out


def estimate(
    jobs: list[tuple[str, Task, int]],
    pilot: list[dict[str, Any]],
    offline: Callable[[list[Task]], dict[str, dict[str, Usage]]],
) -> dict[str, Any]:
    """Tokens and cost of `jobs`, from the pilot's measured usage where there is one."""
    by_model: dict[str, list[Task]] = defaultdict(list)
    for model, task, _ in jobs:
        by_model[model].append(task)
    result: dict[str, Any] = {}
    for model, tasks in by_model.items():
        measured = [r for r in pilot if r["agent"] == model]
        if measured:
            per_tier: dict[str, list[Usage]] = defaultdict(list)
            for r in measured:
                per_tier[r["tier"]].append(_usage(r))
            everyone = [u for us in per_tier.values() for u in us]

            def mean(us: list[Usage]) -> Usage:
                return _scale(sum(us, Usage()), 1 / len(us))

            total = sum((mean(per_tier.get(t.tier) or everyone) for t in tasks), Usage())
            scenarios = {"expected": total}
            basis = f"pilot: {len(measured)} measured episodes, mean usage per tier"
        else:
            usage = offline(sorted({t.id: t for t in tasks}.values(), key=lambda t: t.id))
            scenarios = {s: sum((usage[t.id][s] for t in tasks), Usage()) for s in ("low", "high")}
            basis = (
                f"offline: oracle path at {CHARS_PER_TOKEN} chars/token; "
                f"output {OUTPUT_PER_CALL} tokens per call; 'high' = {HIGH_PATH_FACTOR}x calls"
            )
        result[model] = {
            "episodes": len(tasks),
            "basis": basis,
            "priced": model in PRICES_PER_MTOK,
            **{
                name: {"tokens": vars(u), "total_tokens": u.total, "cost_usd": u.cost_usd(model)}
                for name, u in scenarios.items()
            },
        }
    return result


# --- run --------------------------------------------------------------------------------
def run(
    jobs: list[tuple[str, Task, int]],
    make_agent: Callable[[str, Task], Agent],
    manager: EpisodeManager,
    run_id: str,
    settings: dict[str, Any],
    concurrency: int,
    max_cost_usd: float | None,
) -> list[dict[str, Any]]:
    log_path = RUNS_DIR / f"{run_id}.jsonl"
    errors_path = RUNS_DIR / f"{run_id}.errors.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    spent = {"usd": 0.0}
    stop = threading.Event()
    done: list[dict[str, Any]] = []

    def work(job: tuple[str, Task, int]) -> None:
        model, task, trial = job
        if stop.is_set():
            return
        started = time.perf_counter()
        record = run_episode(manager, task, make_agent(model, task), model, config.SEED)
        record.update(trial=trial, run_id=run_id, llm=settings)
        record["wall_s"] = round(time.perf_counter() - started, 2)
        attach_step_usage(record)
        meta = record["agent_meta"]
        line = json.dumps(record, ensure_ascii=False, sort_keys=True, default=str) + "\n"
        with lock:
            failed = meta["stopped_by"] == "llm_error"
            with (errors_path if failed else log_path).open("a") as f:
                f.write(line)
            if not failed:
                done.append(record)
            spent["usd"] += meta["cost_usd"] or 0.0
            status = "API ERROR" if failed else ("pass" if record["passed"] else "fail")
            print(
                f"{model:20} {task.id:11} t{trial} {status:9} score {record['score']:.2f} "
                f"steps {record['steps']:2} {meta['stopped_by']:13} "
                f"${meta['cost_usd'] or 0:.4f} (run total ${spent['usd']:.2f})",
                flush=True,
            )
            if max_cost_usd is not None and spent["usd"] >= max_cost_usd and not stop.is_set():
                print(f"spend cap ${max_cost_usd} reached: no new episodes start", flush=True)
                stop.set()

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for future in [pool.submit(work, job) for job in jobs]:
            future.result()  # re-raise a worker's crash instead of hiding it
    return done


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--models", required=True, help="comma-separated model ids")
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--tasks", default="all", help="all | easy | medium | hard | pilot | ids")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument(
        "--provider",
        default=config.LLM_PROVIDER,
        help="anthropic | openai_compatible | openai_responses | mock",
    )
    p.add_argument("--run-id", help="log name; defaults to llm-pilot or llm-<tasks>")
    p.add_argument("--token-budget", type=int, default=config.LLM_TOKEN_BUDGET)
    p.add_argument("--max-cost-usd", type=float, help="start no new episode past this spend")
    p.add_argument("--yes", action="store_true", help="actually run (paid for real providers)")
    args = p.parse_args(argv)

    tasks = load_tasks()
    selected = select_tasks(tasks, args.tasks)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    run_id = args.run_id or ("llm-pilot" if args.tasks == "pilot" else f"llm-{args.tasks}")
    if args.provider == "mock":
        run_id = f"mock-{run_id}"
    log_path = RUNS_DIR / f"{run_id}.jsonl"

    every, jobs = plan_jobs(models, selected, args.trials, log_path)
    print(f"run {run_id}: {len(every)} episodes planned, {len(every) - len(jobs)} already logged")

    manager = EpisodeManager(tasks)
    try:
        if args.provider != "mock":
            pilot = read_log(RUNS_DIR / "llm-pilot.jsonl")
            if not pilot and (RUNS_DIR / "llm-pilot.jsonl.gz").exists():  # a fresh clone
                pilot = load_runs(RUNS_DIR / "llm-pilot.jsonl.gz")
            report = {
                "command": " ".join(["python -m deskgym.eval.run_eval", *(argv or sys.argv[1:])]),
                "run_id": run_id,
                "episodes_to_run": len(jobs),
                "effort": config.LLM_EFFORT,
                "prices_per_mtok": {m: PRICES_PER_MTOK.get(m) for m in models},
                "models": estimate(jobs, pilot, lambda ts: offline_usage(manager, ts)),
            }
            print(json.dumps(report["models"], indent=2))
            if not args.yes:
                # Only this estimate-only run writes the file, so it keeps the estimate the
                # spend was approved on: a --yes run, or a resumed one, just prints its own.
                out = config.REPORTS_DIR / f"cost_estimate_{run_id}.json"
                out.write_text(json.dumps(report, indent=2) + "\n")
                print(f"wrote {out}")
                print("nothing run: add --yes to make these (paid) calls")
                return
        if not jobs:
            print("nothing to do")
        else:
            settings = {
                "provider": args.provider,
                "effort": config.LLM_EFFORT,
                "max_tokens": config.LLM_MAX_TOKENS,
                "token_budget": args.token_budget,
            }
            make_agent = agent_factory(args.provider, args.token_budget)
            run(jobs, make_agent, manager, run_id, settings, args.concurrency, args.max_cost_usd)

        records = sorted(read_log(log_path), key=key)
        save_runs(RUNS_DIR / f"{run_id}.jsonl.gz", records)
        for model in models:
            mine = [r for r in records if r["agent"] == model]
            if mine:
                passed = sum(r["passed"] for r in mine)
                cost = sum(r["agent_meta"]["cost_usd"] or 0 for r in mine)
                print(f"{model}: passed {passed}/{len(mine)}, cost ${cost:.2f}")
    finally:
        manager.close_all()


if __name__ == "__main__":
    main()
