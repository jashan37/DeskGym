import pytest
import yaml
from pydantic import ValidationError

from deskgym.tasks import Task, load_tasks

VALID = {
    "id": "easy-999",
    "tier": "easy",
    "rules": ["H3"],
    "instruction": "Reply to ticket #1 and resolve it.",
    "ticket_ids": [1],
    "expect": [{"table": "tickets", "op": "update", "where": {"id": 1}}],
}


def write_task(root, tier, data, name=None):
    folder = root / tier
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name or data['id']}.yaml").write_text(yaml.safe_dump(data))


def test_shipped_tasks_load() -> None:
    tasks = load_tasks()
    assert tasks, "expected at least one task"
    assert all(t.expect for t in tasks.values())


def test_public_view_hides_the_grading_spec() -> None:
    public = Task.model_validate(VALID).public()
    assert set(public) == {"id", "tier", "instruction"}


@pytest.mark.parametrize(
    "change",
    [
        {"expect": []},  # would score 0/0 and let a no-op agent pass
        {"rules": ["P9"]},
        {"ticket_ids": []},
        {"expect": [{"table": "tool_calls", "op": "insert"}]},  # audit log is never graded
        {"surprise": True},  # typos in field names must not be silently ignored
    ],
)
def test_invalid_specs_are_rejected(change) -> None:
    with pytest.raises(ValidationError):
        Task.model_validate({**VALID, **change})


def test_loader_checks_folder_and_file_name(tmp_path) -> None:
    write_task(tmp_path, "medium", VALID)  # tier says easy, folder says medium
    with pytest.raises(ValueError, match="folder"):
        load_tasks(tmp_path)


def test_loader_checks_id_matches_file_name(tmp_path) -> None:
    write_task(tmp_path, "easy", VALID, name="easy-000")
    with pytest.raises(ValueError, match="file name"):
        load_tasks(tmp_path)
