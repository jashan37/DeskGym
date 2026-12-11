"""Re-grading a stored episode from its logged diff, as scripts/regrade.py does."""

from deskgym.eval.runner import regrade
from deskgym.tasks import load_tasks

TASK = load_tasks()["easy-001"]  # reply on ticket 274 naming Addresses and Delete, resolve it


def stored_episode() -> dict:
    """easy-001 done right, but logged with a failing grade (as by an older grader)."""
    reply = {
        "table": "ticket_messages",
        "op": "insert",
        "id": 900,
        "row": {"id": 900, "ticket_id": 274, "author": "agent", "body": "Open Addresses, Delete."},
        "fields": {},
    }
    resolve = {
        "table": "tickets",
        "op": "update",
        "id": 274,
        "row": {"id": 274, "status": "resolved"},
        "fields": {"status": ["open", "resolved"]},
    }
    return {
        "task_id": "easy-001",
        "changes": [reply, resolve],
        "violations": [],
        "score": 0.5,
        "passed": False,
        "checks": [],
        "collateral": [],
    }


def test_regrade_fixes_a_stale_grade_and_keeps_the_first_one() -> None:
    record = stored_episode()
    assert regrade(record, TASK)
    assert record["passed"] and record["score"] == 1.0
    assert all(c["passed"] for c in record["checks"])
    assert record["regraded"] == {"score": 0.5, "passed": False}

    # Idempotent: a second pass changes nothing and keeps the original grade.
    assert not regrade(record, TASK)
    assert record["regraded"] == {"score": 0.5, "passed": False}


def test_an_up_to_date_record_is_left_alone() -> None:
    record = stored_episode()
    regrade(record, TASK)
    del record["regraded"]
    assert not regrade(record, TASK) and "regraded" not in record
