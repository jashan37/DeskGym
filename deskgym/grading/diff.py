"""Row-level diff between two snapshots of the graded tables.

Grading compares the database before the agent acted with the database
after; it never reads the transcript. tool_calls (the audit log) is left
out: every step writes to it by design, so it says nothing about outcomes.
"""

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

import psycopg

from deskgym.config import IST
from deskgym.db.snapshot import read_tables
from deskgym.db.tables import TABLES, Row

GRADED_TABLES = tuple(t for t in TABLES if t != "tool_calls")

Snapshot = dict[str, dict[int, Row]]  # table -> primary key -> row


@dataclass(frozen=True)
class Change:
    table: str
    op: Literal["insert", "update", "delete"]
    id: int
    row: Row  # the row after the change (before it, for a delete)
    # For updates only: column -> (before, after), just the columns that changed.
    fields: dict[str, tuple[Any, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form for API responses and logs."""
        return {
            "table": self.table,
            "op": self.op,
            "id": self.id,
            "row": {k: _plain(v) for k, v in self.row.items()},
            "fields": {k: [_plain(a), _plain(b)] for k, (a, b) in self.fields.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Change":
        """Rebuild a change from a log, so stored episodes can be re-graded offline."""
        fields = {k: (a, b) for k, (a, b) in data["fields"].items()}
        return cls(data["table"], data["op"], data["id"], data["row"], fields)


def _plain(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime):
        return value.astimezone(IST).isoformat()
    return value


def take_snapshot(conn: psycopg.Connection, tables: tuple[str, ...] = GRADED_TABLES) -> Snapshot:
    return {table: {r["id"]: r for r in rows} for table, rows in read_tables(conn, tables).items()}


def diff(before: Snapshot, after: Snapshot) -> list[Change]:
    """Every inserted, updated and deleted row, ordered by table name then id."""
    changes: list[Change] = []
    for table in sorted(before.keys() | after.keys()):
        old, new = before.get(table, {}), after.get(table, {})
        for row_id in sorted(old.keys() | new.keys()):
            if row_id not in old:
                changes.append(Change(table, "insert", row_id, new[row_id]))
            elif row_id not in new:
                changes.append(Change(table, "delete", row_id, old[row_id]))
            else:
                fields = {
                    col: (old[row_id].get(col), value)
                    for col, value in new[row_id].items()
                    if old[row_id].get(col) != value
                }
                if fields:
                    changes.append(Change(table, "update", row_id, new[row_id], fields))
    return changes
