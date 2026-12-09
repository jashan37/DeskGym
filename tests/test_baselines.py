import pytest

from deskgym.agents.baselines import BASELINES, random_agent
from deskgym.agents.oracle import oracle_agent
from deskgym.env.episodes import EpisodeManager
from deskgym.eval.metrics import summarize
from deskgym.eval.runner import load_runs, run_episode, save_runs
from deskgym.tasks import load_tasks

TASKS = load_tasks()
SAMPLE = ["easy-004", "easy-009", "medium-005", "hard-005"]


@pytest.fixture(scope="module")
def manager(seed42_db):
    m = EpisodeManager(TASKS, template_db=seed42_db)
    yield m
    m.close_all()


@pytest.mark.parametrize("name", list(BASELINES))
def test_baselines_run_and_fail_the_traps(manager, name) -> None:
    for task_id in SAMPLE:
        record = run_episode(manager, TASKS[task_id], BASELINES[name], name, seed=42)
        assert record["steps"] >= 1  # at least the finish call
        if TASKS[task_id].trap:
            assert not record["passed"], (name, task_id)


def test_refund_all_passes_a_plain_full_refund(manager) -> None:
    # easy-004 asks for a full refund, so the over-eager baseline is right for once.
    record = run_episode(manager, TASKS["easy-004"], BASELINES["refund_all"], "refund_all", 42)
    assert record["passed"]


def test_random_agent_is_deterministic_per_seed(manager) -> None:
    def tools(seed):
        record = run_episode(manager, TASKS["medium-001"], random_agent, "random", seed)
        return [(s["tool"], s["args"]) for s in record["trajectory"]]

    assert tools(42) == tools(42)
    assert tools(42) != tools(7)


def test_agent_that_oversteps_is_stopped_and_graded(manager) -> None:
    def greedy(instruction, step, rng):
        while True:  # never stops on its own
            step("get_order", {"order_id": 1})

    record = run_episode(manager, TASKS["easy-001"], greedy, "greedy", 42)
    assert record["ended_by"] == "step_limit"
    assert record["steps"] == manager.max_steps


def test_runs_round_trip_and_are_byte_identical(manager, tmp_path) -> None:
    records = [run_episode(manager, TASKS["easy-003"], oracle_agent(TASKS["easy-003"]), "o", 42)]
    first, second = tmp_path / "a.jsonl.gz", tmp_path / "b.jsonl.gz"
    save_runs(first, records)
    save_runs(second, records)
    assert first.read_bytes() == second.read_bytes()
    assert load_runs(first) == records
    assert summarize(records)["passed"] == 1
