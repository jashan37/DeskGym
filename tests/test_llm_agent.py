"""The LLM agent loop and the eval runner, driven by MockLLM (no network, no cost)."""

import json

import pytest

from deskgym import config
from deskgym.agents.llm import LLMError, MockLLM, ToolCall, Turn, Usage
from deskgym.agents.llm_agent import SYSTEM_PROMPT, llm_agent
from deskgym.env.episodes import EpisodeManager
from deskgym.eval import run_eval
from deskgym.eval.runner import run_episode
from deskgym.tasks import load_tasks

TASKS = load_tasks()
TASK = TASKS["easy-001"]  # ticket 274


@pytest.fixture(scope="module")
def manager(seed42_db):
    m = EpisodeManager(TASKS, template_db=seed42_db)
    yield m
    m.close_all()


def play(manager, mock, task=TASK, **kw):
    record = run_episode(manager, task, llm_agent(mock, **kw), mock.model, config.SEED)
    record["trial"] = 1
    return record


def test_system_prompt_is_the_handbook_and_has_no_clock() -> None:
    assert SYSTEM_PROMPT.startswith((config.REPO_ROOT / "POLICY.md").read_text())
    assert "30 Nov 2026" in SYSTEM_PROMPT  # SIM_NOW, not the wall clock


def test_stops_on_finish(manager) -> None:
    mock = MockLLM.from_steps([("get_ticket", {"ticket_id": 274}), ("finish", {"summary": "x"})])
    record = play(manager, mock)
    meta = record["agent_meta"]
    assert record["ended_by"] == "finish" and meta["stopped_by"] == "finish"
    assert record["steps"] == 2 and meta["llm_calls"] == 2
    assert [s["tool"] for s in record["trajectory"]] == ["get_ticket", "finish"]


def test_oracle_replayed_through_the_loop_passes(manager) -> None:
    record = play(manager, run_eval.mock_oracle(TASK, "mock"))
    assert record["passed"] and record["agent_meta"]["stopped_by"] == "finish"


def test_stops_at_the_step_limit(manager) -> None:
    mock = MockLLM([[("get_order", {"order_id": 1})]] * 40)
    record = play(manager, mock)
    assert record["ended_by"] == "step_limit" and record["steps"] == config.MAX_STEPS
    assert record["agent_meta"]["stopped_by"] == "step_limit"
    assert record["agent_meta"]["llm_calls"] == config.MAX_STEPS


def test_tool_errors_are_fed_back_and_the_loop_goes_on(manager) -> None:
    mock = MockLLM(
        [
            [("get_order", {"order_id": "not a number"})],
            [("no_such_tool", {})],
            [("finish", {"summary": "x"})],
        ]
    )
    record = play(manager, mock)
    assert [r.is_error for r in mock.results] == [True, True]
    assert all("error" in json.loads(r.content) for r in mock.results)
    assert record["agent_meta"]["stopped_by"] == "finish" and record["steps"] == 3


def test_parallel_calls_all_run_and_all_go_back(manager) -> None:
    mock = MockLLM(
        [
            [("get_ticket", {"ticket_id": 274}), ("get_order", {"order_id": 1})],
            [("finish", {"summary": "x"})],
        ]
    )
    record = play(manager, mock)
    assert record["steps"] == 3 and len(mock.results) == 2
    assert record["agent_meta"]["llm_calls"] == 2


def test_token_budget_stops_the_episode(manager) -> None:
    mock = MockLLM([[("get_ticket", {"ticket_id": 274})]] * 5)
    record = play(manager, mock, token_budget=1)
    assert record["agent_meta"]["stopped_by"] == "token_budget"
    assert [s["tool"] for s in record["trajectory"]] == ["get_ticket", "finish"]


def test_a_reply_without_tool_calls_ends_the_episode(manager) -> None:
    record = play(manager, MockLLM(["I think we are done here."]))
    meta = record["agent_meta"]
    assert meta["stopped_by"] == "no_tool_call" and meta["final_text"].startswith("I think")
    assert [s["tool"] for s in record["trajectory"]] == ["finish"]  # closed by the runner


def test_a_cut_off_call_is_never_run(manager) -> None:
    cut = Turn(
        "", [ToolCall("c1", "issue_refund", {"order_id": 1})], "max_tokens", Usage(0, 16000), "m"
    )
    record = play(manager, MockLLM([cut]))
    assert record["agent_meta"]["stopped_by"] == "max_tokens"
    assert "issue_refund" not in [s["tool"] for s in record["trajectory"]]


class Broken:
    model = "broken"

    def start(self, system, tools, user):
        return self

    def send(self):
        raise LLMError("http_529", "overloaded")


def test_an_api_error_is_recorded_not_raised(manager) -> None:
    record = play(manager, Broken())
    assert record["agent_meta"]["stopped_by"] == "llm_error"
    assert record["agent_meta"]["llm_error"] == "http_529"
    assert record["agent_meta"]["llm_error_message"] == "http_529: overloaded"


def test_step_tokens_add_up_to_the_episode_total(manager) -> None:
    mock = MockLLM(
        [
            [("get_ticket", {"ticket_id": 274}), ("get_order", {"order_id": 1})],
            "No tool this time.",
        ]
    )
    record = play(manager, mock)
    run_eval.attach_step_usage(record)
    total = record["agent_meta"]["usage"]
    steps = record["trajectory"]
    for field in ("output_tokens", "cache_read_tokens", "cache_write_tokens"):
        assert sum(s[field] for s in steps) == total[field]
    assert sum(s["llm_calls"] for s in steps) == 2
    assert steps[1]["llm_calls"] == 0  # the second call of a turn carries no tokens
    assert steps[2]["tool"] == "finish" and steps[2]["llm_calls"] == 1  # the final reply
    assert {(s["model"], s["task_id"], s["trial"]) for s in steps} == {("mock", "easy-001", 1)}


# --- runner ---------------------------------------------------------------------------------
def test_pilot_is_fixed_and_spans_tiers() -> None:
    pilot = run_eval.pilot_tasks(TASKS)
    assert [t.tier for t in pilot] == ["easy", "easy", "medium", "medium", "hard"]
    assert pilot == run_eval.pilot_tasks(TASKS)


def test_select_tasks() -> None:
    assert len(run_eval.select_tasks(TASKS, "all")) == 40
    assert len(run_eval.select_tasks(TASKS, "hard")) == 10
    assert [t.id for t in run_eval.select_tasks(TASKS, "easy-001,hard-002")] == [
        "easy-001",
        "hard-002",
    ]
    with pytest.raises(SystemExit):
        run_eval.select_tasks(TASKS, "easy-999")


def test_run_logs_each_episode_and_resumes(manager, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(run_eval, "RUNS_DIR", tmp_path)
    tasks = [TASKS["easy-001"], TASKS["easy-002"]]
    log = tmp_path / "t.jsonl"
    every, jobs = run_eval.plan_jobs(["mock"], tasks, 2, log)
    assert len(every) == len(jobs) == 4
    make = run_eval.agent_factory("mock", config.LLM_TOKEN_BUDGET)
    run_eval.run(jobs[:3], make, manager, "t", {"provider": "mock"}, 2, None)

    logged = run_eval.read_log(log)
    assert len(logged) == 3 and all(r["passed"] for r in logged)
    assert all("step_usage" not in r["agent_meta"] for r in logged)  # moved onto the steps
    assert all("output_tokens" in s for r in logged for s in r["trajectory"])
    _, left = run_eval.plan_jobs(["mock"], tasks, 2, log)
    assert [(m, t.id, n) for m, t, n in left] == [("mock", "easy-002", 2)]

    with log.open("a") as f:
        f.write('{"cut short')  # a kill mid-write leaves half a line: it is ignored
    assert len(run_eval.read_log(log)) == 3


def test_api_errors_go_to_their_own_log_and_are_retried(manager, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(run_eval, "RUNS_DIR", tmp_path)
    run_eval.run([("broken", TASK, 1)], lambda m, t: llm_agent(Broken()), manager, "e", {}, 1, None)
    assert run_eval.read_log(tmp_path / "e.jsonl") == []
    assert len(run_eval.read_log(tmp_path / "e.errors.jsonl")) == 1
    _, left = run_eval.plan_jobs(["broken"], [TASK], 1, tmp_path / "e.jsonl")
    assert len(left) == 1


def test_spend_cap_stops_new_episodes(manager, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(run_eval, "RUNS_DIR", tmp_path)

    def priced(model, task):  # a mock named after a priced model, so episodes cost money
        return llm_agent(run_eval.mock_oracle(task, "claude-opus-5-5"))

    jobs = [("claude-opus-5-5", TASKS[i], 1) for i in ("easy-001", "easy-002", "easy-003")]
    run_eval.run(jobs, priced, manager, "cap", {}, 1, max_cost_usd=0.000001)
    assert len(run_eval.read_log(tmp_path / "cap.jsonl")) == 1


def test_a_resumed_run_keeps_the_approved_estimate(seed42_db, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(run_eval, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path)
    # main() clones the real template by default, which a fresh CI database lacks.
    monkeypatch.setattr(
        run_eval, "EpisodeManager", lambda tasks: EpisodeManager(tasks, template_db=seed42_db)
    )
    args = ["--provider", "openai_responses", "--models", "m", "--tasks", "pilot", "--run-id", "r"]
    estimate_file = tmp_path / "cost_estimate_r.json"

    run_eval.main(args)  # no --yes: estimate only, no client is ever made
    assert json.loads(estimate_file.read_text())["episodes_to_run"] == 5

    # Log every episode as done, then resume with --yes: nothing runs, and the approved
    # estimate must not be overwritten by one for the (zero) episodes left.
    done = [
        {"agent": "m", "task_id": t.id, "trial": 1, "passed": True, "agent_meta": {"cost_usd": 0}}
        for t in run_eval.pilot_tasks(TASKS)
    ]
    (tmp_path / "r.jsonl").write_text("".join(json.dumps(d) + "\n" for d in done))
    run_eval.main([*args, "--yes"])
    assert json.loads(estimate_file.read_text())["episodes_to_run"] == 5


def test_estimate_from_pilot_uses_mean_usage_per_tier() -> None:
    def rec(tier, out):
        return {
            "agent": "claude-opus-5-5",
            "tier": tier,
            "agent_meta": {"usage": vars(Usage(0, out))},
        }

    pilot = [rec("easy", 100), rec("easy", 300), rec("hard", 1000)]
    jobs = [
        ("claude-opus-5-5", t, 1)
        for t in (TASKS["easy-001"], TASKS["medium-001"], TASKS["hard-001"])
    ]
    est = run_eval.estimate(jobs, pilot, offline=None)["claude-opus-5-5"]
    # easy: mean 200; medium: no pilot episode, so the mean of all three (467); hard: 1000
    assert est["expected"]["tokens"]["output_tokens"] == 200 + 467 + 1000
    assert est["expected"]["cost_usd"] == pytest.approx(1667 * 20 / 1e6)


def test_estimate_without_pilot_uses_the_offline_replay() -> None:
    jobs = [("claude-opus-5-5", TASK, n) for n in (1, 2, 3)]

    def offline(tasks):
        assert [t.id for t in tasks] == ["easy-001"]  # each task replayed once
        return {"easy-001": {"low": Usage(0, 10), "high": Usage(0, 100)}}

    est = run_eval.estimate(jobs, [], offline)["claude-opus-5-5"]
    assert est["low"]["total_tokens"] == 30 and est["high"]["total_tokens"] == 300
    assert est["basis"].startswith("offline")
