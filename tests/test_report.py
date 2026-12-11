"""The committed report must match the committed data it is built from.

If a run log or a reports/*.json file changes without `uv run python -m
deskgym.eval.report`, results.md is stale and this fails. Only text is compared: the PNGs
depend on the fonts of the machine that draws them.
"""

import json

from deskgym import config
from deskgym.eval import report


def test_results_md_and_metrics_json_are_up_to_date() -> None:
    built = report.build(report.load_agents())
    committed = json.loads((config.REPORTS_DIR / "metrics.json").read_text())
    assert json.loads(json.dumps(built)) == committed
    assert report.markdown(built) == (config.REPORTS_DIR / "results.md").read_text()


def test_every_model_failure_is_listed_with_a_category() -> None:
    built = report.build(report.load_agents())
    for name in built["models"]:
        failed = sum(built["failures"][name].values())
        listed = [f for f in built["model_failures"] if f["agent"] == name]
        assert len(listed) == failed
        assert all(f["category"] and f["what_failed"] for f in listed)
