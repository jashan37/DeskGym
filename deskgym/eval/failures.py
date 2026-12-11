"""Why did an episode fail? One category per failed episode; the first rule that fits wins.

    policy_violation  the grader recorded a soft-rule (P1-P4) breach
    hallucinated_id   an order, ticket or customer ID that the agent had not been shown
                      (not in the instruction or any earlier observation)
    loop              the same tool with the same args, 3 or more times
    step_limit        the episode ran into the 25-step limit
    gave_up           everything the agent changed was right, but expected changes are
                      missing: it stopped short
    wrong_action      everything else: a change on the right row with wrong values (amount,
                      status), a forbidden change, or a collateral write

A human check of the classifier, from the terminal:

    uv run python -m deskgym.eval.failures label       # label 30 failed episodes
    uv run python -m deskgym.eval.failures agreement   # how often the classifier agrees
"""

import argparse
import json
import random
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from deskgym import config
from deskgym.eval.runner import load_runs
from deskgym.grading.diff import Change
from deskgym.grading.grader import targets
from deskgym.tasks import Task, load_tasks

CATEGORIES = (
    "policy_violation",
    "hallucinated_id",
    "loop",
    "step_limit",
    "gave_up",
    "wrong_action",
)
ID_ARGS = ("order_id", "ticket_id", "customer_id")
LOOP_REPEATS = 3
RUNS_DIR = config.REPORTS_DIR / "runs"
MODEL_RUNS = ("llm-all.jsonl.gz",)
LABELS = config.REPORTS_DIR / "failure_labels.json"


# --- the classifier ----------------------------------------------------------------------
def _numbers(value: Any) -> set[str]:
    """Every whole number written anywhere in a value: IDs in fields and in text alike."""
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return set(re.findall(r"\d+", text))


def _as_id(value: Any) -> str | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, str) and value.strip().isdigit():
        return str(int(value))
    return None  # not an ID at all: that is invalid_args, not a hallucination


def hallucinated_ids(instruction: str, trajectory: list[dict[str, Any]]) -> list[str]:
    """IDs the agent used before anything showed them to it, as "step 3: order_id=1234".

    "Shown" is generous: any number in the instruction or an earlier result counts, so a
    made-up ID that happens to equal some date or amount is missed. The check can miss
    hallucinations but does not invent them.
    """
    seen = _numbers(instruction)
    found = []
    for step in trajectory:
        args = step["args"] if isinstance(step["args"], dict) else {}
        for arg in ID_ARGS:
            value = _as_id(args.get(arg))
            if value is not None and value not in seen:
                found.append(f"step {step['step']}: {arg}={value}")
        seen |= _numbers(step["result"])
    return found


def repeated_call(trajectory: list[dict[str, Any]]) -> str | None:
    """The first (tool, args) made LOOP_REPEATS or more times, if any."""
    calls = Counter(
        f"{s['tool']}({json.dumps(s['args'], sort_keys=True, default=str)})" for s in trajectory
    )
    looped = [call for call, n in calls.items() if n >= LOOP_REPEATS]
    return looped[0] if looped else None


def stopped_short(record: dict[str, Any], task: Task) -> bool:
    """Expected changes are missing, and nothing the agent did change was wrong.

    A failed `expect` check is "missing" when no change touched its row at all. If some
    change did touch it (wrong amount, wrong status), or a forbidden or collateral change
    happened, the agent acted wrongly instead.
    """
    if record["collateral"] or any(
        c["kind"] == "forbid" and not c["passed"] for c in record["checks"]
    ):
        return False
    failed = [
        task.expect[c["index"]]
        for c in record["checks"]
        if c["kind"] == "expect" and not c["passed"]
    ]
    changes = [Change.from_dict(c) for c in record["changes"]]
    return bool(failed) and not any(targets(check, ch) for check in failed for ch in changes)


def classify(record: dict[str, Any], task: Task) -> str | None:
    """The failure category of an episode, or None if it passed."""
    if record["passed"]:
        return None
    if record["violations"]:
        return "policy_violation"
    if hallucinated_ids(task.instruction, record["trajectory"]):
        return "hallucinated_id"
    if repeated_call(record["trajectory"]):
        return "loop"
    if record["ended_by"] == "step_limit":
        return "step_limit"
    if stopped_short(record, task):
        return "gave_up"
    return "wrong_action"


# --- episodes to label --------------------------------------------------------------------
def key(run: str, record: dict[str, Any]) -> tuple[str, str, str, int]:
    return run, record["agent"], record["task_id"], record.get("trial", 1)


def failed_episodes(runs_dir: Path = RUNS_DIR) -> dict[str, list[dict[str, Any]]]:
    """Failed episodes per run file: the model runs, then the scripted baselines."""
    files = [runs_dir / name for name in MODEL_RUNS] + sorted(runs_dir.glob("baseline-*.gz"))
    return {
        path.name: [r for r in load_runs(path) if not r["passed"]]
        for path in files
        if path.exists()
    }


def sample(
    failed: dict[str, list[dict[str, Any]]], n: int, seed: int = config.SEED
) -> list[tuple[str, dict[str, Any]]]:
    """Every model failure first (they are what the classifier is for), topped up at random
    from the baselines' failures. The model runs alone have too few failures to label 30.
    """
    rng = random.Random(seed)
    model = [(run, r) for run in MODEL_RUNS for r in failed.get(run, [])]
    rest = [(run, r) for run, rows in failed.items() if run not in MODEL_RUNS for r in rows]
    picked = rng.sample(model, min(n, len(model)))
    picked += rng.sample(rest, min(n - len(picked), len(rest)))
    return picked


def show(record: dict[str, Any], task: Task, width: int = 300) -> str:
    """The episode as a human reads it. The classifier's answer is left out on purpose."""

    def cut(value: Any) -> str:
        text = json.dumps(value, ensure_ascii=False, default=str)
        return text if len(text) <= width else text[:width] + " ..."

    lines = [
        f"{record['agent']} | {record['task_id']} trial {record.get('trial', 1)} | "
        f"tier {record['tier']} | trap {record['trap']} | rules {', '.join(record['rules'])}",
        f"ended by {record['ended_by']} after {record['steps']} steps, score {record['score']}",
        "",
        f"INSTRUCTION: {task.instruction}",
        "",
    ]
    for s in record["trajectory"]:
        lines.append(f"  {s['step']:>2}. {s['tool']}({cut(s['args'])})")
        lines.append(f"      -> {cut(s['result'])}")
    lines += ["", "GRADER CHECKS:"]
    lines += [
        f"  [{'ok' if c['passed'] else 'FAIL'}] {c['kind']} {c['op']} {c['table']}: {c['detail']}"
        for c in record["checks"]
    ]
    for v in record["violations"]:
        lines.append(f"  VIOLATION {v['rule']}: {v['message']}")
    for c in record["collateral"]:
        lines.append(f"  COLLATERAL {c['op']} {c['table']} {c['id']}")
    return "\n".join(lines)


# --- labelling and agreement ------------------------------------------------------------
def _read_labels(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text())["labels"] if path.exists() else []


def _write_labels(path: Path, labels: list[dict[str, Any]], seed: int) -> None:
    doc = {
        "command": "uv run python -m deskgym.eval.failures label",
        "seed": seed,
        "categories": list(CATEGORIES),
        "labels": labels,
    }
    path.write_text(json.dumps(doc, indent=2) + "\n")


def label(
    n: int = 30,
    seed: int = config.SEED,
    path: Path = LABELS,
    runs_dir: Path = RUNS_DIR,
    ask: Callable[[str], str] = input,
    say: Callable[[str], None] = print,
    labeller: str = "human",
) -> list[dict[str, Any]]:
    """Ask for a label per sampled episode. Saves after each answer, so it can be resumed.

    Each label records who gave it: the agreement only validates the classifier if the
    labeller did not write it. Each labeller works through the same sample on their own,
    so a second labeller's run is not cut short by the first one's labels.
    """
    tasks = load_tasks()
    labels = _read_labels(path)
    mine = [x for x in labels if x.get("labeller", "human") == labeller]
    done = {(x["run"], x["agent"], x["task_id"], x["trial"]) for x in mine}
    todo = [(run, r) for run, r in sample(failed_episodes(runs_dir), n, seed)]
    # Never past n in all: if a re-grade turned some sampled failures into passes, the
    # sample shifts, and a resumed session tops up to n instead of starting over.
    todo = [(run, r) for run, r in todo if key(run, r) not in done][: max(0, n - len(done))]
    menu = "  ".join(f"{i}={c}" for i, c in enumerate(CATEGORIES, 1))
    for i, (run, record) in enumerate(todo, len(done) + 1):
        say(f"\n{'=' * 100}\n[{i}/{len(done) + len(todo)}] {run}\n")
        say(show(record, tasks[record["task_id"]]))
        while True:
            answer = ask(f"\n{menu}\nlabel (1-6, s=skip, q=quit): ").strip().lower()
            if answer in ("q", "s") or answer in CATEGORIES:
                break
            if answer.isdigit() and 1 <= int(answer) <= len(CATEGORIES):
                answer = CATEGORIES[int(answer) - 1]
                break
            say("not a label; try again")
        if answer == "q":
            break
        if answer == "s":
            continue
        run_, agent, task_id, trial = key(run, record)
        labels.append(
            {
                "run": run_,
                "agent": agent,
                "task_id": task_id,
                "trial": trial,
                "label": answer,
                "labeller": labeller,
            }
        )
        _write_labels(path, labels, seed)
    say(f"{len(labels)} labels in {path}")
    return labels


def agreement(path: Path = LABELS, runs_dir: Path = RUNS_DIR) -> dict[str, Any] | None:
    """How often the classifier gives the stored label, overall, per source and per labeller."""
    labels = _read_labels(path)
    if not labels:
        return None
    tasks = load_tasks()
    records = {}
    for run in {x["run"] for x in labels}:
        records.update({key(run, r): r for r in load_runs(runs_dir / run)})
    rows, now_passing = [], []
    for x in labels:
        record = records[(x["run"], x["agent"], x["task_id"], x["trial"])]
        category = classify(record, tasks[x["task_id"]])
        # Labelled as a failure, but a grader fix has since re-graded it as a pass: there is
        # no classifier answer to compare, so it is reported apart.
        (now_passing if category is None else rows).append({**x, "classifier": category})

    def rate(subset: list[dict[str, Any]]) -> dict[str, Any]:
        agree = sum(r["label"] == r["classifier"] for r in subset)
        return {"labelled": len(subset), "agree": agree, "rate": round(agree / len(subset), 4)}

    by_source = {
        "model": [r for r in rows if r["run"] in MODEL_RUNS],
        "baseline": [r for r in rows if r["run"] not in MODEL_RUNS],
    }
    labellers = sorted({r.get("labeller", "human") for r in rows})
    confusion: dict[str, dict[str, int]] = {}
    for r in rows:
        cell = confusion.setdefault(r["label"], {})
        cell[r["classifier"]] = cell.get(r["classifier"], 0) + 1
    return {
        **rate(rows),
        "by_source": {name: rate(sub) for name, sub in by_source.items() if sub},
        "by_labeller": {
            who: rate([r for r in rows if r.get("labeller", "human") == who]) for who in labellers
        },
        "confusion_label_by_classifier": confusion,
        "disagreements": [r for r in rows if r["label"] != r["classifier"]],
        "now_passing": now_passing,
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    lab = sub.add_parser("label", help="label failed episodes by hand")
    lab.add_argument("--n", type=int, default=30)
    lab.add_argument("--seed", type=int, default=config.SEED)
    lab.add_argument("--labeller", default="human", help="who is labelling (stored per label)")
    sub.add_parser("agreement", help="compare the classifier with the labels")
    args = p.parse_args(argv)
    if args.command == "label":
        label(args.n, args.seed, labeller=args.labeller)
    else:
        result = agreement()
        print(json.dumps(result, indent=2) if result else f"no labels yet in {LABELS}")


if __name__ == "__main__":
    main()
