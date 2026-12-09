"""Environment, rule and grader code must use config.SIM_NOW, never the wall clock.

A single `datetime.now()` in a tool would make "refund within 30 days" depend on
the day you run the tests. This scans the code and SQL that make up the
simulation. agents/ and eval/ are left out on purpose: they need real time to
measure latency.
"""

import ast
import re
from pathlib import Path

import deskgym

PKG = Path(deskgym.__file__).parent
SIMULATION_PATHS = [
    PKG / "config.py",
    PKG / "db",
    PKG / "datagen",
    PKG / "env",
    PKG / "grading",
    PKG / "tasks",  # task YAML carries setup_sql
]

# (object name, method) pairs that read the wall clock.
PY_CLOCK_CALLS = {
    ("datetime", "now"),
    ("datetime", "utcnow"),
    ("datetime", "today"),
    ("date", "today"),
    ("time", "time"),
}
SQL_CLOCK = re.compile(
    r"\b(now\s*\(\s*\)|current_timestamp|current_date|localtimestamp|"
    r"clock_timestamp|statement_timestamp|transaction_timestamp)",
    re.IGNORECASE,
)


def python_clock_calls(source: str) -> list[int]:
    """Line numbers of wall-clock calls. AST-based, so comments and docstrings don't count."""
    lines = []
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and (node.func.value.id, node.func.attr) in PY_CLOCK_CALLS
        ):
            lines.append(node.lineno)
    return lines


def sql_clock_calls(source: str) -> list[int]:
    lines = []
    for lineno, line in enumerate(source.splitlines(), start=1):
        code = line.split("--", 1)[0]  # ignore SQL comments
        if SQL_CLOCK.search(code):
            lines.append(lineno)
    return lines


def _files() -> list[Path]:
    files = []
    for path in SIMULATION_PATHS:
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files.extend(p for p in path.rglob("*") if p.suffix in {".py", ".sql", ".yaml", ".yml"})
    return sorted(files)


def test_detectors_catch_clock_calls() -> None:
    # Guards against the scan passing only because the detectors are broken.
    py = "\n".join(
        [
            "from datetime import datetime",
            "# datetime.now() in a comment is fine",
            "x = datetime.now()",
        ]
    )
    assert python_clock_calls(py) == [3]
    sql = "-- now() in a comment is fine\ncreated_at timestamptz DEFAULT now()\n"
    assert sql_clock_calls(sql) == [2]


def test_simulation_code_never_reads_wall_clock() -> None:
    offenders = []
    for path in _files():
        source = path.read_text()
        hits = python_clock_calls(source) if path.suffix == ".py" else sql_clock_calls(source)
        offenders += [f"{path.relative_to(PKG)}:{line}" for line in hits]
    assert offenders == [], f"use config.SIM_NOW instead of the wall clock: {offenders}"
