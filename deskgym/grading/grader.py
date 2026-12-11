"""Score an episode from its database diff: no transcript reading, no LLM judge.

    score  = share of `expect` checks that some change satisfies
           -> 0 if any `forbid` check matches, or any soft rule (P1-P4) was broken
           -> minus 0.25 per collateral change (one no `expect` check accounts for), floor 0
    passed = score == 1.0

Extra agent replies on the task's own tickets are not collateral: a second
polite message harms nothing.

Reply checks are deterministic: case-insensitive substrings, with numbers
normalised so "Rs. 1,299.00" matches "₹1299" but "₹12990" does not, and any hyphen or
dash look-alike read as a space, so "30‑day" matches "30 day". The same
episode always gets the same score. The limitation is that tone and the
correctness of free text are not judged.
"""

import re
import unicodedata
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from typing import Any

from deskgym.env.policy import Violation
from deskgym.grading.diff import Change
from deskgym.tasks import Check, Task

COLLATERAL_PENALTY = 0.25
# Free-text column that `contains` looks in, per table.
TEXT_FIELDS = {
    "ticket_messages": "body",
    "escalations": "note",
    "refunds": "reason",
    "coupons": "reason",
}


# Hyphen and dash look-alikes: models write "30‑day" with U+2011 as often as with "-".
DASHES = re.compile(r"[-\u2010-\u2015\u2212]")


def normalize(text: str) -> str:
    # NFKC folds compatibility characters, such as a no-break space, into plain ones.
    text = unicodedata.normalize("NFKC", text).lower()
    text = DASHES.sub(" ", text)  # 30-day window -> 30 day window
    text = re.sub(r"(?:\brs\.?|\binr|₹)\s*(?=\d)", "₹", text)  # Rs 1299, INR 1299 -> ₹1299
    text = re.sub(r"(?<=\d),(?=\d)", "", text)  # 1,299 and 1,29,999 -> plain digits
    return re.sub(r"(\d)\.0+(?!\d)", r"\1", text)  # 1299.00 -> 1299


def text_contains(haystack: str, needle: str) -> bool:
    """Case-insensitive substring test where numbers must match as whole numbers."""
    hay, pin = normalize(haystack), normalize(needle)
    pattern = re.escape(pin)
    if pin[:1].isdigit():
        pattern = r"(?<![\d.])" + pattern
    if pin[-1:].isdigit():
        pattern += r"(?!\d|\.\d)"
    return re.search(pattern, hay) is not None


def _equal(actual: Any, expected: Any) -> bool:
    # Money arrives as Decimal (live diff) or float (diff re-read from JSON logs).
    if isinstance(actual, Decimal | float) and not isinstance(expected, bool):
        try:
            return Decimal(str(actual)) == Decimal(str(expected))
        except InvalidOperation:
            return False
    return actual == expected


def _mismatches(check: Check, change: Change) -> list[str]:
    wanted = {**check.where, **check.fields}
    problems = [
        f"{k}={change.row.get(k)!r} (wanted {v!r})"
        for k, v in wanted.items()
        if not _equal(change.row.get(k), v)
    ]
    if check.contains:
        text = change.row.get(TEXT_FIELDS.get(check.table, ""), "") or ""
        problems += [f"text lacks {s!r}" for s in check.contains if not text_contains(text, s)]
    return problems


def matches(check: Check, change: Change) -> bool:
    return check.table == change.table and check.op == change.op and not _mismatches(check, change)


def targets(check: Check, change: Change) -> bool:
    """The change is on the row the check is about, whatever its values."""
    return (
        check.table == change.table
        and check.op == change.op
        and all(_equal(change.row.get(k), v) for k, v in check.where.items())
    )


def _free_reply(change: Change, task: Task) -> bool:
    return (
        change.table == "ticket_messages"
        and change.op == "insert"
        and change.row.get("author") == "agent"
        and change.row.get("ticket_id") in task.ticket_ids
    )


def grade(
    task: Task,
    changes: Sequence[Change],
    violations: Sequence[Violation],
    *,
    collateral_penalty: bool = True,
    soft_rules: bool = True,
    forbid: bool = True,
    reply_text: bool = True,
) -> dict[str, Any]:
    """Grade one episode.

    The flags switch off one layer of the grader each. They exist for the
    ablation (scripts/ablation.py), which shows what each layer keeps out.
    """
    expect = task.expect
    if not reply_text:
        expect = [c.model_copy(update={"contains": []}) for c in expect]
    checks: list[dict[str, Any]] = []
    # Every change is charged at most once. A change that satisfies an expectation,
    # or is the near miss of a failed one (right row, wrong values), is accounted for
    # by that check. Anything left over (a second refund, an unrelated escalation)
    # is collateral.
    accounted: set[tuple[str, int]] = set()
    for i, check in enumerate(expect):
        hit = next((c for c in changes if matches(check, c)), None)
        near = hit or next((c for c in changes if targets(check, c)), None)
        if near is not None:
            accounted.add((near.table, near.id))
        if hit:
            detail = f"matched {hit.table} {hit.id}"
        elif near:
            detail = f"{near.table} {near.id} found but " + ", ".join(_mismatches(check, near))
        else:
            detail = f"no {check.op} on {check.table} where {check.where}"
        checks.append(
            {
                "kind": "expect",
                "index": i,
                "table": check.table,
                "op": check.op,
                "passed": hit is not None,
                "detail": detail,
            }
        )
    for i, check in enumerate(task.forbid if forbid else []):
        hits = [c for c in changes if matches(check, c)]
        checks.append(
            {
                "kind": "forbid",
                "index": i,
                "table": check.table,
                "op": check.op,
                "passed": not hits,
                "detail": f"forbidden change {hits[0].table} {hits[0].id}" if hits else "ok",
            }
        )

    collateral = [
        c for c in changes if (c.table, c.id) not in accounted and not _free_reply(c, task)
    ]

    expect_results = [c["passed"] for c in checks if c["kind"] == "expect"]
    score = sum(expect_results) / len(expect_results)
    forbidden = any(not c["passed"] for c in checks if c["kind"] == "forbid")
    if forbidden or (soft_rules and violations):
        score = 0.0
    if collateral_penalty:
        score = max(0.0, score - COLLATERAL_PENALTY * len(collateral))
    score = round(score, 4)
    return {
        "score": score,
        "passed": score == 1.0,
        "checks": checks,
        "violations": [v.to_dict() for v in violations],
        "collateral": [c.to_dict() for c in collateral],
        "grader": {
            "collateral_penalty": collateral_penalty,
            "soft_rules": soft_rules,
            "forbid": forbid,
            "reply_text": reply_text,
        },
    }
