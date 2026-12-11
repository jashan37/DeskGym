"""Per-model metrics on hand-built records: no database needed."""

import numpy as np
import pytest

from deskgym.eval.metrics import bootstrap, model_metrics, rule_hits


def rec(task, trial, passed, tier="easy", score=None, steps=3, meta=True, **extra):
    r = {
        "task_id": task,
        "trial": trial,
        "passed": passed,
        "score": float(passed) if score is None else score,
        "tier": tier,
        "steps": steps,
        "trajectory": [],
        "violations": [],
        **extra,
    }
    if meta:
        r["agent_meta"] = {
            "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_tokens": 0},
            "llm_latency_s": 2.0,
            "cost_usd": 0.01,
        }
    return r


def test_pass_at_1_and_pass_hat_k() -> None:
    # t1 passes 3/3, t2 passes 2/3, t3 passes 0/3, t4 passes 3/3.
    pattern = {"t1": [1, 1, 1], "t2": [1, 0, 1], "t3": [0, 0, 0], "t4": [1, 1, 1]}
    records = [rec(t, k + 1, bool(p)) for t, ps in pattern.items() for k, p in enumerate(ps)]
    m = model_metrics(records)
    assert m["pass@1"]["value"] == round(8 / 12, 4)
    assert m["pass^k"] == {"k": 3, "value": 0.5, "ci95": m["pass^k"]["ci95"]}  # t1 and t4
    lo, hi = m["pass@1"]["ci95"]
    assert 0 <= lo <= m["pass@1"]["value"] <= hi <= 1
    assert m["per_episode"] == {"steps": 3, "tokens": 15, "llm_latency_s": 2.0, "cost_usd": 0.01}


def test_bootstrap_resamples_whole_tasks_and_is_seeded() -> None:
    always, never = [True, True, True], [False, False, False]
    grid = np.array([always, never])
    first = bootstrap(grid, resamples=200, seed=1)
    assert first == bootstrap(grid, resamples=200, seed=1)
    # A task is drawn with all its trials, so pass@1 and pass^3 move together here.
    assert first["pass@1"] == first["pass^k"]
    assert bootstrap(np.array([always] * 5))["pass@1"] == [1.0, 1.0]


def test_uneven_trials_are_refused() -> None:
    with pytest.raises(ValueError, match="same number of trials"):
        model_metrics([rec("t1", 1, True), rec("t1", 2, True), rec("t2", 1, True)])


def test_rule_hits_count_tool_refusals_and_grader_violations() -> None:
    refusal = {"error": {"code": "approval_required", "message": "H2: refunds above ..."}}
    not_a_rule = {"error": {"code": "not_found", "message": "order 9 does not exist"}}
    r = rec(
        "t1",
        1,
        False,
        trajectory=[{"result": refusal}, {"result": not_a_rule}, {"result": {"ok": 1}}],
        violations=[{"rule": "P1"}, {"rule": "P1"}],
    )
    hits = rule_hits([r])
    assert hits["H2"] == 1 and hits["P1"] == 2
    assert sum(hits.values()) == 3


def test_scripted_agents_have_no_tokens_or_cost() -> None:
    m = model_metrics(
        [rec("t1", 1, True, meta=False), rec("t2", 1, False, tier="hard", meta=False)]
    )
    assert m["per_episode"]["tokens"] is None and m["per_episode"]["cost_usd"] is None
    assert m["per_episode"]["steps"] == 3
    assert m["by_tier"]["easy"]["pass_rate"] == 1.0 and m["by_tier"]["hard"]["pass_rate"] == 0.0
