"""The failure classifier and the labelling CLI, on hand-built episodes of easy-001.

easy-001 expects a reply on ticket 274 (mentioning Addresses and Delete) and the ticket
set to resolved.
"""

import gzip
import json

import pytest

from deskgym.eval import failures
from deskgym.eval.failures import classify, hallucinated_ids, repeated_call, stopped_short
from deskgym.tasks import load_tasks

TASK = load_tasks()["easy-001"]
REPLY = {
    "table": "ticket_messages",
    "op": "insert",
    "id": 900,
    "row": {"id": 900, "ticket_id": 274, "author": "agent", "body": "Open Addresses, tap Delete."},
    "fields": {},
}


def step(n, tool, args, result=None):
    return {"step": n, "tool": tool, "args": args, "result": result or {"ok": True}}


def episode(*, trajectory=(), changes=(), expect_passed=(False, False), **extra):
    checks = [
        {"kind": "expect", "index": i, "op": c.op, "table": c.table, "passed": p, "detail": ""}
        for i, (c, p) in enumerate(zip(TASK.expect, expect_passed, strict=True))
    ]
    record = {
        "agent": "m",
        "task_id": "easy-001",
        "trial": 1,
        "tier": "easy",
        "trap": False,
        "rules": ["H3"],
        "passed": False,
        "score": 0.0,
        "steps": len(trajectory) or 1,
        "ended_by": "finish",
        "violations": [],
        "collateral": [],
        "checks": checks,
        "changes": list(changes),
        "trajectory": list(trajectory) or [step(1, "finish", {"summary": ""})],
    }
    return {**record, **extra}


def test_a_passed_episode_has_no_category() -> None:
    assert classify(episode(passed=True), TASK) is None


def test_categories_in_priority_order() -> None:
    violation = [{"rule": "P1", "table": "refunds", "row_id": 1, "message": "late"}]
    made_up = [step(1, "get_order", {"order_id": 99999})]
    looping = [step(i, "get_ticket", {"ticket_id": 274}) for i in (1, 2, 3)]

    # A violation outranks everything else in the same episode.
    both = episode(violations=violation, trajectory=made_up + looping)
    assert classify(both, TASK) == "policy_violation"
    assert classify(episode(trajectory=made_up + looping), TASK) == "hallucinated_id"
    assert classify(episode(trajectory=looping, ended_by="step_limit"), TASK) == "loop"
    assert classify(episode(ended_by="step_limit"), TASK) == "step_limit"
    assert classify(episode(), TASK) == "gave_up"  # did nothing, broke nothing


def test_an_id_counts_as_seen_once_any_earlier_result_shows_it() -> None:
    trajectory = [
        step(1, "get_ticket", {"ticket_id": 274}, {"ticket": {"id": 274, "order_id": 1994}}),
        step(2, "get_order", {"order_id": "1994"}),  # shown in step 1, even as a string
        step(3, "get_customer", {"customer_id": 345}),  # never shown
        step(4, "get_order", {"order_id": "abc"}),  # not an ID: invalid args, not invented
    ]
    assert hallucinated_ids(TASK.instruction, trajectory) == ["step 3: customer_id=345"]
    # Only *earlier* results count: an ID first seen in its own call's result is invented.
    late = [step(1, "get_customer", {"customer_id": 7}, {"customer": {"id": 7}})]
    assert hallucinated_ids(TASK.instruction, late) == ["step 1: customer_id=7"]


def test_a_loop_needs_identical_args() -> None:
    varied = [step(i, "get_ticket", {"ticket_id": 274 + i}) for i in (1, 2, 3)]
    assert repeated_call(varied) is None
    same = [step(i, "list_orders", {"customer_id": 1, "status": "x"}) for i in (1, 2)]
    same.append(step(3, "list_orders", {"status": "x", "customer_id": 1}))  # key order differs
    assert repeated_call(same) is not None


def test_gave_up_versus_wrong_action() -> None:
    # Replied correctly but never resolved: right so far, then stopped.
    partial = episode(changes=[REPLY], expect_passed=(True, False))
    assert stopped_short(partial, TASK) and classify(partial, TASK) == "gave_up"

    # Touched the ticket, but set the wrong status: a wrong action, not giving up.
    pending = {
        "table": "tickets",
        "op": "update",
        "id": 274,
        "row": {"id": 274, "status": "pending"},
        "fields": {"status": ["open", "pending"]},
    }
    wrong = episode(changes=[REPLY, pending], expect_passed=(True, False))
    assert classify(wrong, TASK) == "wrong_action"

    # A forbidden or collateral change is wrong even when the rest is only missing.
    assert classify(episode(collateral=[{"op": "insert"}]), TASK) == "wrong_action"
    forbid = episode()
    forbid["checks"].append({"kind": "forbid", "index": 0, "passed": False})
    assert classify(forbid, TASK) == "wrong_action"


# --- labelling ----------------------------------------------------------------------------
@pytest.fixture
def runs(tmp_path):
    """A model run with 2 failures (and 1 pass) and a baseline run with 3 failures."""
    model = [
        episode(agent="m", trial=1),
        episode(agent="m", trial=2, passed=True),
        episode(agent="m", trial=3, ended_by="step_limit"),
    ]
    baseline = [{**episode(agent="noop"), "task_id": "easy-001", "trial": n} for n in (1, 2, 3)]
    for name, rows in (("llm-all.jsonl.gz", model), ("baseline-noop.jsonl.gz", baseline)):
        with gzip.open(tmp_path / name, "wt") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    return tmp_path


def test_sample_takes_every_model_failure_then_tops_up_from_baselines(runs) -> None:
    picked = failures.sample(failures.failed_episodes(runs), n=4)
    sources = [run for run, _ in picked]
    assert sources.count("llm-all.jsonl.gz") == 2 and sources.count("baseline-noop.jsonl.gz") == 2
    assert picked == failures.sample(failures.failed_episodes(runs), n=4)  # seeded


def test_label_saves_as_it_goes_and_resumes(runs) -> None:
    labels = runs / "labels.json"
    answers = iter(["7", "nonsense", "4", "q"])  # bad input is asked again; q stops
    shown: list[str] = []
    kw = {"n": 3, "path": labels, "runs_dir": runs, "say": shown.append}
    failures.label(ask=lambda _: next(answers), **kw)
    assert [x["label"] for x in json.loads(labels.read_text())["labels"]] == ["step_limit"]
    assert any("INSTRUCTION:" in s for s in shown)
    assert not any("step_limit" in s and "classifier" in s for s in shown)

    # Resume: only the two unlabelled episodes are asked about.
    more = iter(["gave_up", "s"])
    failures.label(ask=lambda _: next(more), **kw)
    saved = json.loads(labels.read_text())["labels"]
    assert len(saved) == 2

    result = failures.agreement(labels, runs)
    assert result["labelled"] == 2
    assert set(result["by_source"]) <= {"model", "baseline"}
    assert result["agree"] == sum(
        v
        for given, row in result["confusion_label_by_classifier"].items()
        for clf, v in row.items()
        if given == clf
    )


def test_agreement_without_labels_is_none(tmp_path) -> None:
    assert failures.agreement(tmp_path / "none.json", tmp_path) is None


def test_labels_on_episodes_regraded_as_passes_are_set_apart(runs) -> None:
    labels = runs / "labels.json"
    answers = iter(["gave_up", "step_limit"])
    failures.label(n=2, path=labels, runs_dir=runs, ask=lambda _: next(answers), say=print)

    # A grader fix turns the model's trial-1 failure into a pass.
    path = runs / "llm-all.jsonl.gz"
    with gzip.open(path, "rt") as f:
        rows = [json.loads(line) for line in f]
    rows[0]["passed"] = True
    with gzip.open(path, "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)

    result = failures.agreement(labels, runs)
    assert result["labelled"] == 1
    assert [(x["agent"], x["trial"]) for x in result["now_passing"]] == [("m", 1)]


def test_a_resumed_session_never_goes_past_n(runs) -> None:
    labels = runs / "labels.json"
    first = iter(["gave_up", "q"])
    failures.label(n=3, path=labels, runs_dir=runs, ask=lambda _: next(first), say=print)
    asked = []

    def answer(prompt):
        asked.append(prompt)
        return "gave_up"

    failures.label(n=3, path=labels, runs_dir=runs, ask=answer, say=print)
    assert len(json.loads(labels.read_text())["labels"]) == 3 and len(asked) == 2


def test_each_label_records_who_gave_it(runs) -> None:
    labels = runs / "labels.json"
    first = iter(["gave_up", "q"])
    failures.label(n=2, path=labels, runs_dir=runs, ask=lambda _: next(first), say=print)
    rest = iter(["step_limit", "gave_up"])
    failures.label(
        n=2, path=labels, runs_dir=runs, ask=lambda _: next(rest), say=print, labeller="claude"
    )
    saved = json.loads(labels.read_text())["labels"]
    assert [x["labeller"] for x in saved] == ["human", "claude", "claude"]
    # The human's resumed run sees only their own labels, so it asks for the one left.
    last = iter(["step_limit"])
    failures.label(n=2, path=labels, runs_dir=runs, ask=lambda _: next(last), say=print)
    saved = json.loads(labels.read_text())["labels"]
    assert [x["labeller"] for x in saved] == ["human", "claude", "claude", "human"]
    by_labeller = failures.agreement(labels, runs)["by_labeller"]
    assert {w: x["labelled"] for w, x in by_labeller.items()} == {"human": 2, "claude": 2}
