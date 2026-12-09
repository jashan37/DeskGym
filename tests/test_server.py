import httpx
import pytest
from fastapi.testclient import TestClient
from test_episodes import TASK

from deskgym.env.client import DeskGymEnv
from deskgym.env.server import create_app


@pytest.fixture
def http(seed42_db):
    app = create_app({TASK.id: TASK}, template_db=seed42_db, max_steps=5, cleanup_on_start=False)
    with TestClient(app) as client:  # runs the app's startup and shutdown
        yield client


@pytest.fixture
def env(http):
    return DeskGymEnv(http=http)


def test_tasks_never_expose_the_grading_spec(http) -> None:
    (task,) = http.get("/tasks").json()
    assert set(task) == {"id", "tier", "instruction"}
    assert "expect" not in http.get(f"/tasks/{TASK.id}").json()
    assert http.get("/tasks/nope").status_code == 404


def test_start_returns_instruction_tools_and_limit(http) -> None:
    start = http.post("/episodes", json={"task_id": TASK.id}).json()
    assert start["instruction"] == TASK.instruction
    assert start["max_steps"] == 5
    assert {t["name"] for t in start["tools"]} >= {"issue_refund", "finish"}
    assert http.post("/episodes", json={"task_id": "nope"}).status_code == 404


def test_full_episode_through_the_client(env) -> None:
    env.reset(TASK.id)
    out = env.step("get_ticket", {"ticket_id": 9001})
    assert out["step"] == 1 and not out["done"]
    assert out["observation"]["ticket"]["id"] == 9001

    env.step("send_reply", {"ticket_id": 9001, "body": "Sorry, refund on its way"})
    result = env.finish("replied")
    assert result["ended_by"] == "finish"
    assert result["steps"] == 3  # the finish call counts as a step
    assert [c["table"] for c in result["changes"]] == ["ticket_messages"]
    # TASK expects ticket 9001 to be updated; a reply alone meets 0 of 1 checks.
    assert (result["score"], result["passed"]) == (0.0, False)
    assert "no update on tickets" in result["checks"][0]["detail"]

    trajectory = env.trajectory()
    assert [s["tool"] for s in trajectory["steps"]] == ["get_ticket", "send_reply", "finish"]


def test_agent_mistakes_are_observations_not_http_errors(env) -> None:
    env.reset(TASK.id)
    out = env.step("get_order", ["not", "an", "object"])
    assert out["observation"]["error"]["code"] == "invalid_args"
    assert out["step"] == 1  # still counted


def test_stepping_a_finished_episode_is_a_conflict(env) -> None:
    env.reset(TASK.id)
    env.finish()
    with pytest.raises(httpx.HTTPStatusError) as exc:
        env.step("get_order", {"order_id": 1})
    assert exc.value.response.status_code == 409
    assert env.finish()["ended_by"] == "finish"  # finishing again just returns the result


def test_client_needs_reset_first(env) -> None:
    with pytest.raises(RuntimeError):
        env.step("get_order", {"order_id": 1})
