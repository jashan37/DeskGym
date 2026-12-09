import json

from factories import add_customer, add_order, add_ticket

from deskgym.env.tools import call_tool
from deskgym.grading.diff import GRADED_TABLES, diff, take_snapshot


def test_no_actions_means_no_changes(db) -> None:
    assert diff(take_snapshot(db), take_snapshot(db)) == []


def test_reads_do_not_show_up(db) -> None:
    before = take_snapshot(db)
    call_tool(db, "get_order", {"order_id": 1})
    call_tool(db, "list_tickets", {"status": "open"})
    assert diff(before, take_snapshot(db)) == []


def test_insert_and_update_are_keyed_by_primary_key(db) -> None:
    customer = add_customer(db)
    ticket = add_ticket(db, customer, add_order(db, customer))
    before = take_snapshot(db)

    reply = call_tool(db, "send_reply", {"ticket_id": ticket, "body": "On it"})
    call_tool(db, "update_ticket_status", {"ticket_id": ticket, "status": "resolved"})
    changes = diff(before, take_snapshot(db))

    assert [(c.table, c.op, c.id) for c in changes] == [
        ("ticket_messages", "insert", reply["message"]["id"]),
        ("tickets", "update", ticket),
    ]
    update = changes[1]
    assert update.fields == {"status": ("open", "resolved")}  # only what changed


def test_delete_is_reported_with_the_old_row(db) -> None:
    customer = add_customer(db)
    ticket = add_ticket(db, customer)
    before = take_snapshot(db)
    db.execute("DELETE FROM ticket_messages WHERE ticket_id = %s", (ticket,))
    changes = diff(before, take_snapshot(db))
    assert [c.op for c in changes] == ["delete"]
    assert changes[0].row["author"] == "customer"


def test_audit_log_is_excluded(db) -> None:
    assert "tool_calls" not in GRADED_TABLES
    before = take_snapshot(db)
    db.execute(
        "INSERT INTO tool_calls (episode_id, step, tool, args, result, created_at) "
        "VALUES ('ep', 1, 'get_order', '{}', '{}', '2026-11-30T12:00:00+05:30')"
    )
    assert diff(before, take_snapshot(db)) == []


def test_changes_serialise_to_json(db) -> None:
    order = add_order(db, add_customer(db), total="900.00")
    before = take_snapshot(db)
    call_tool(db, "issue_refund", {"order_id": order, "amount_inr": 900, "reason": "broken"})
    payload = [c.to_dict() for c in diff(before, take_snapshot(db))]
    assert json.loads(json.dumps(payload))[0]["row"]["amount_inr"] == 900.0
