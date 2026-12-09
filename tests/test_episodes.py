import psycopg
import pytest

from deskgym.db import admin
from deskgym.env.episodes import (
    EpisodeManager,
    EpisodeOver,
    UnknownEpisode,
    UnknownTask,
    cleanup_orphans,
    clone,
)
from deskgym.tasks import Task

# A scenario of its own: rows with ids >= 9001 never collide with generated data or
# with ids the identity sequences hand out during an episode. Delivered on 24 Oct,
# so a refund on 30 Nov is 37 days late (P1).
SETUP_SQL = """
INSERT INTO customers (id, name, email, city, tier, created_at) VALUES
  (9001, 'Asha Rao', 'asha.rao9001@example.com', 'Mysuru', 'gold', '2025-01-01T10:00:00+05:30');
INSERT INTO orders (id, customer_id, status, placed_at, promised_by, shipped_at, delivered_at,
                    total_inr) VALUES
  (9001, 9001, 'delivered', '2026-10-20T10:00:00+05:30', '2026-10-25T10:00:00+05:30',
   '2026-10-21T10:00:00+05:30', '2026-10-24T10:00:00+05:30', 1299.00);
INSERT INTO order_items (id, order_id, product_id, qty, unit_price_inr, damaged) VALUES
  (90001, 9001, 1, 1, 1299.00, true);
INSERT INTO tickets (id, customer_id, order_id, category, status, priority, subject, body,
                     created_at) VALUES
  (9001, 9001, 9001, 'damaged', 'open', 'normal', 'Damaged item', 'It arrived broken.',
   '2026-11-29T10:00:00+05:30');
"""

TASK = Task.model_validate(
    {
        "id": "test-001",
        "tier": "easy",
        "rules": ["P1"],
        "instruction": "Handle ticket #9001.",
        "ticket_ids": [9001],
        "setup_sql": SETUP_SQL,
        "expect": [{"table": "tickets", "op": "update", "where": {"id": 9001}}],
    }
)


@pytest.fixture
def manager(seed42_db):
    m = EpisodeManager({TASK.id: TASK}, template_db=seed42_db, max_steps=5)
    yield m
    m.close_all()


def test_start_clones_template_and_applies_setup(manager) -> None:
    episode = manager.start("test-001")
    assert episode.db_name.startswith("ep_")
    assert episode.db_name in admin.list_databases("ep_")
    # Scenario rows are in the "before" snapshot, so they are not graded as agent work.
    assert 9001 in episode.before["tickets"]
    observation = manager.step(episode.id, "get_ticket", {"ticket_id": 9001})["observation"]
    assert observation["ticket"]["subject"] == "Damaged item"


def test_unknown_task_and_episode(manager) -> None:
    with pytest.raises(UnknownTask):
        manager.start("nope")
    with pytest.raises(UnknownEpisode):
        manager.step("nope", "get_order", {"order_id": 1})


def test_finish_diffs_checks_rules_and_drops_database(manager) -> None:
    episode = manager.start("test-001")
    refund = {"order_id": 9001, "amount_inr": 1299, "reason": "damaged"}
    manager.step(episode.id, "issue_refund", refund)
    result = manager.finish(episode.id, "refunded")

    assert result["ended_by"] == "finish"
    assert [(c["table"], c["op"]) for c in result["changes"]] == [("refunds", "insert")]
    assert [v["rule"] for v in result["violations"]] == ["P1"]  # 37 days after delivery
    assert result["score"] == 0.0 and result["passed"] is False  # a P1 breach zeroes it
    assert episode.db_name not in admin.list_databases("ep_")
    assert manager.finish(episode.id) is result  # idempotent


def test_every_call_is_logged_including_failures(manager) -> None:
    episode = manager.start("test-001")
    manager.step(episode.id, "get_order", {"order_id": 9001})
    manager.step(episode.id, "get_order", {"order_id": "not a number"})
    manager.step(episode.id, "no_such_tool", {})
    manager.finish(episode.id)
    steps = manager.trajectory(episode.id)["steps"]
    assert [s["tool"] for s in steps] == ["get_order", "get_order", "no_such_tool", "finish"]
    assert [s["step"] for s in steps] == [1, 2, 3, 4]
    assert "error" in steps[1]["result"] and "error" in steps[2]["result"]


def test_step_limit_ends_the_episode(manager) -> None:
    episode = manager.start("test-001")
    responses = [manager.step(episode.id, "get_order", {"order_id": 1}) for _ in range(5)]
    assert [r["done"] for r in responses] == [False] * 4 + [True]
    with pytest.raises(EpisodeOver):
        manager.step(episode.id, "get_order", {"order_id": 1})
    assert manager.finish(episode.id)["ended_by"] == "step_limit"


def test_episodes_are_isolated(manager) -> None:
    first, second = manager.start("test-001"), manager.start("test-001")
    manager.step(first.id, "send_reply", {"ticket_id": 9001, "body": "hello"})
    thread = manager.step(second.id, "get_ticket", {"ticket_id": 9001})["observation"]
    assert thread["ticket"]["messages"] == []  # the first episode's reply is not visible


def test_clone_ends_stray_sessions_on_the_template(make_scratch_db) -> None:
    template = make_scratch_db()
    copy_name = f"{template}_copy"
    stray = admin.connect(template)  # e.g. a forgotten psql window
    try:
        clone(copy_name, template)
        assert copy_name in admin.list_databases(copy_name)
        with pytest.raises(psycopg.OperationalError):
            stray.execute("SELECT 1")  # the server ended this session
    finally:
        stray.close()
        admin.drop_database(copy_name)


def test_cleanup_drops_orphaned_episode_databases(seed42_db) -> None:
    clone("ep_orphan00", seed42_db)
    assert "ep_orphan00" in cleanup_orphans()
    assert "ep_orphan00" not in admin.list_databases("ep_")
