"""Write reports/results.md, reports/metrics.json and the charts from what is in reports/.

    uv run python -m deskgym.eval.report

Nothing is run here: every number is read from a file in reports/, and each section of
results.md names the file and the command that produced it. Re-running gives the same
output byte for byte.
"""

import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402

from deskgym import config  # noqa: E402
from deskgym.agents.baselines import BASELINES  # noqa: E402
from deskgym.env.policy import RULES  # noqa: E402
from deskgym.eval import failures  # noqa: E402
from deskgym.eval.metrics import RESAMPLES, model_metrics  # noqa: E402
from deskgym.eval.runner import load_runs  # noqa: E402
from deskgym.tasks import TIERS, load_tasks  # noqa: E402

REPORTS = config.REPORTS_DIR
RUNS = REPORTS / "runs"
FIGURES = REPORTS / "figures"
MODEL_RUN = "llm-all.jsonl.gz"

# Chart styling: a validated categorical order (fixed, never cycled), text inks for text.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


# --- data ---------------------------------------------------------------------------------
def _json(name: str) -> dict[str, Any]:
    return json.loads((REPORTS / name).read_text())


def load_agents() -> dict[str, list[dict[str, Any]]]:
    """Episode records per agent: the models first, then the baselines, then the oracle."""
    models = load_runs(RUNS / MODEL_RUN)
    agents = {
        name: [r for r in models if r["agent"] == name]
        for name in sorted({r["agent"] for r in models})
    }
    for name in BASELINES:
        agents[name] = load_runs(RUNS / f"baseline-{name}.jsonl.gz")
    agents["oracle"] = load_runs(RUNS / "oracle.jsonl.gz")
    return agents


def build(agents: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    tasks = load_tasks()
    categories = {
        name: Counter(failures.classify(r, tasks[r["task_id"]]) for r in rows if not r["passed"])
        for name, rows in agents.items()
    }
    models = sorted({r["agent"] for r in load_runs(RUNS / MODEL_RUN)})
    return {
        "command": "uv run python -m deskgym.eval.report",
        "models": models,
        "metrics": {name: model_metrics(rows) for name, rows in agents.items()},
        "failures": {
            name: {c: counts[c] for c in failures.CATEGORIES} for name, counts in categories.items()
        },
        "model_failures": [
            {
                "agent": r["agent"],
                "task_id": r["task_id"],
                "trial": r["trial"],
                "category": failures.classify(r, tasks[r["task_id"]]),
                "what_failed": _what_failed(r),
            }
            for name in models
            for r in sorted(agents[name], key=lambda r: (r["task_id"], r["trial"]))
            if not r["passed"]
        ],
        "regraded": [
            {
                "agent": r["agent"],
                "task_id": r["task_id"],
                "trial": r["trial"],
                "from_score": r["regraded"]["score"],
                "to_score": r["score"],
            }
            for name in models
            for r in sorted(agents[name], key=lambda r: (r["task_id"], r["trial"]))
            if "regraded" in r
        ],
        "labels": failures.agreement(),
        "settings": {name: agents[name][0].get("llm") for name in models},
    }


def _what_failed(record: dict[str, Any]) -> str:
    parts = [c["detail"] for c in record["checks"] if not c["passed"]]
    parts += [f"collateral {c['op']} on {c['table']}" for c in record["collateral"]]
    parts += [f"{v['rule']}: {v['message']}" for v in record["violations"]]
    return "; ".join(parts)


# --- charts -------------------------------------------------------------------------------
def _axes(width: float, height: float) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(width, height), dpi=150)
    fig.patch.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    return fig, ax


def _save(fig: plt.Figure, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.tight_layout()
    fig.savefig(path, metadata={"Software": None})  # no version stamp: same bytes each run
    plt.close(fig)
    return path


def chart_tiers(report: dict[str, Any]) -> Path:
    models = report["models"]
    fig, ax = _axes(7.4, 3.4)
    width = 0.8 / (len(models) + 1)
    for i, name in enumerate(models):
        rates = [report["metrics"][name]["by_tier"][t]["pass_rate"] * 100 for t in TIERS]
        xs = [t + (i - (len(models) - 1) / 2) * (width + 0.03) for t in range(len(TIERS))]
        ax.bar(xs, rates, width, color=SERIES[i], label=name, zorder=2)
        for x, rate in zip(xs, rates, strict=True):
            ax.text(x, rate + 1.5, f"{rate:.0f}%", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(range(len(TIERS)), [t.capitalize() for t in TIERS], color=INK)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_title(
        "Pass rate by tier (40 tasks × 3 trials per model)", loc="left", color=INK, fontsize=11
    )
    # Outside the plot, so it never covers a bar label at 100%.
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left", bbox_to_anchor=(1, 1))
    return _save(fig, "pass_rate_by_tier.png")


def chart_failures(report: dict[str, Any]) -> Path:
    rows = [(n, c) for n, c in report["failures"].items() if sum(c.values())]
    fig, ax = _axes(7.2, 0.42 * len(rows) + 1.6)
    for y, (_, counts) in enumerate(reversed(rows)):
        total = sum(counts.values())
        left = 0.0
        for i, cat in enumerate(failures.CATEGORIES):
            share = counts[cat] / total * 100
            if share:
                ax.barh(
                    y,
                    share,
                    0.6,
                    left=left,
                    color=SERIES[i],
                    edgecolor="white",
                    linewidth=1.5,
                    label=cat if y == 0 else None,
                    zorder=2,
                )
                if share >= 9:
                    ax.text(
                        left + share / 2,
                        y,
                        str(counts[cat]),
                        ha="center",
                        va="center",
                        fontsize=8,
                        color=INK,
                    )
            left += share
    labels = [f"{name}  (n={sum(c.values())})" for name, c in reversed(rows)]
    ax.set_yticks(range(len(rows)), labels, color=INK)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_title(
        "Failure categories (share of each agent's failed episodes; counts inside)",
        loc="left",
        color=INK,
        fontsize=11,
    )
    handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES[i]) for i in range(len(SERIES))]
    ax.legend(
        handles,
        failures.CATEGORIES,
        frameon=False,
        fontsize=8,
        labelcolor=INK,
        ncols=3,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.12),
    )
    return _save(fig, "failure_categories.png")


def chart_reset(bench: dict[str, Any]) -> Path:
    rows = [("Re-seed", bench["reseed_ms"]), ("Template clone", bench["template_clone_ms"])]
    fig, ax = _axes(6.4, 2.0)
    for y, (_, stats) in enumerate(rows):
        ax.barh(y, stats["median"], 0.5, color=SERIES[0], zorder=2)
        ax.text(
            stats["median"] + 4,
            y,
            f"{stats['median']:.1f} ms  (p95 {stats['p95']:.1f})",
            va="center",
            fontsize=9,
            color=INK,
        )
    ax.set_yticks(range(len(rows)), [name for name, _ in rows], color=INK)
    ax.set_xlim(0, max(s["median"] for _, s in rows) * 1.45)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_xlabel("milliseconds", color=INK_2, fontsize=9)
    ax.set_title(
        f"Episode reset time, median of {bench['runs']} runs", loc="left", color=INK, fontsize=11
    )
    return _save(fig, "reset_time.png")


# Sequential shades of the first series colour: share of trials passed, none to all.
PASS_SHADES = ["#ececec", "#c6dcf6", "#7cb0ee", "#257de0"]
ABLATION_LABELS = {
    "full": "Full grader",
    "no_reply_text": "No reply-text checks",
    "no_forbid": "No forbid checks",
    "no_soft_rules": "No soft-rule checks",
    "no_collateral": "No collateral penalty",
    "diff_only": "Diff only (all four off)",
}


def chart_task_grid(agents: dict[str, list[dict[str, Any]]]) -> Path:
    """One cell per (agent, task): how many of its trials passed. Traps are marked."""
    tasks = load_tasks()
    order = [
        t for tier in TIERS for t in sorted(tasks.values(), key=lambda t: t.id) if t.tier == tier
    ]
    xs, x = {}, 0.0
    for i, task in enumerate(order):
        if i and task.tier != order[i - 1].tier:
            x += 0.8  # gap between tiers
        xs[task.id] = x
        x += 1
    names = list(agents)
    fig, ax = _axes(10, 0.34 * len(names) + 1.9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    rows = {}
    for row, name in enumerate(names):
        y = -row - (0.5 if row >= 2 else 0) - (0.5 if name == "oracle" else 0)
        rows[name] = y
        for task in order:
            runs = [r for r in agents[name] if r["task_id"] == task.id]
            passed = sum(r["passed"] for r in runs)
            shade = round(passed / len(runs) * (len(PASS_SHADES) - 1))
            ax.add_patch(
                plt.Rectangle((xs[task.id], y - 0.42), 0.84, 0.84, color=PASS_SHADES[shade], lw=0)
            )
        rate = sum(r["passed"] for r in agents[name]) / len(agents[name])
        ax.text(x + 0.5, y, f"{rate * 100:.1f}%", va="center", fontsize=9, color=INK)
    top = max(rows.values()) + 0.42
    for task in order:
        if task.trap:
            ax.plot(xs[task.id] + 0.42, top + 0.45, marker="v", ms=4, color=INK_2, lw=0)
    for tier in TIERS:
        cols = [xs[t.id] for t in order if t.tier == tier]
        ax.text(
            (cols[0] + cols[-1] + 0.84) / 2,
            top + 1.2,
            f"{tier.capitalize()} ({len(cols)} tasks)",
            ha="center",
            fontsize=9,
            color=INK,
        )
    ax.set_yticks(list(rows.values()), names, color=INK)
    ax.set_xticks([])
    ax.set_xlim(-0.3, x + 4)
    ax.set_ylim(min(rows.values()) - 0.8, top + 1.9)
    ax.text(x + 0.5, top + 0.45, "passed", fontsize=8, color=INK_2, va="center")
    ax.set_title(
        "Every task, every agent (models: 3 trials per task; scripted agents: 1)",
        loc="left",
        color=INK,
        fontsize=11,
    )
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in PASS_SHADES]
    labels = ["no trial passed", "1 of 3", "2 of 3", "every trial passed"]
    handles.append(plt.Line2D([], [], marker="v", ms=5, color=INK_2, lw=0))
    labels.append("trap: the obvious action is wrong")
    ax.legend(
        handles,
        labels,
        frameon=False,
        fontsize=8,
        labelcolor=INK,
        ncols=5,
        loc="upper center",
        bbox_to_anchor=(0.47, 0.0),
        handlelength=1.2,
    )
    return _save(fig, "task_grid.png")


def chart_ablation(ablation: dict[str, Any], total: int) -> Path:
    agents = ["reply_resolve", "refund_all"]
    variants = list(ablation["variants"])
    fig, ax = _axes(7.2, 3.3)
    height = 0.36
    for i, name in enumerate(agents):
        for row, variant in enumerate(variants):
            y = -row + (0.5 - i) * (height + 0.04)
            n = ablation["agents"][name]["variants"][variant]["passed"]
            ax.barh(y, n, height, color=SERIES[i], label=name if row == 0 else None, zorder=2)
            ax.text(n + 0.4, y, str(n), va="center", fontsize=8, color=INK)
    ax.set_yticks([-r for r in range(len(variants))], [ABLATION_LABELS[v] for v in variants])
    ax.tick_params(axis="y", colors=INK, length=0)
    ax.set_xlim(0, total)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_xlabel(f"tasks passed (of {total})", color=INK_2, fontsize=9)
    ax.set_title(
        "Grader ablation: switch layers off and the shortcuts start passing",
        loc="left",
        color=INK,
        fontsize=11,
    )
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right")
    return _save(fig, "ablation.png")


# --- markdown ----------------------------------------------------------------------------
def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def ci(c: list[float]) -> str:
    return f"{c[0] * 100:.1f}–{c[1] * 100:.1f}%"


def num(x: float | None, fmt: str = "{:,.1f}") -> str:
    return "–" if x is None else fmt.format(x)


def table(header: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def markdown(report: dict[str, Any]) -> str:
    m, models = report["metrics"], report["models"]
    k = m[models[0]]["pass^k"]["k"]
    tasks = _json("task_stats.json")
    baselines, ablation = _json("baselines.json"), _json("ablation.json")
    reset, parallel, data = (
        _json("bench_reset.json"),
        _json("bench_parallel.json"),
        _json("data_report.json"),
    )
    settings = report["settings"][models[0]] or {}
    agents = list(m)
    out = [
        "# DeskGym results",
        "",
        f"Generated by `{report['command']}` from the files in `reports/`. "
        "Each section names its source.",
        "",
        "## Models",
        "",
        f"Source: `reports/runs/{MODEL_RUN}` (`uv run --env-file .env python -m "
        f"deskgym.eval.run_eval --provider {settings.get('provider')} --models "
        f"{','.join(models)} --tasks all --trials {k} --yes`). "
        f"{m[models[0]]['tasks']} tasks × {k} trials per model, reasoning effort "
        f"`{settings.get('effort')}`, at most {settings.get('max_tokens')} output tokens "
        "per call.",
        "",
        table(
            [
                "Model",
                "Episodes",
                "pass@1 (95% CI)",
                f"pass^{k} (95% CI)",
                "Mean score",
                "Steps / ep",
                "Tokens / ep",
                "LLM s / ep",
                "USD / ep",
                "USD total",
            ],
            [
                [
                    name,
                    x["episodes"],
                    f"{pct(x['pass@1']['value'])} ({ci(x['pass@1']['ci95'])})",
                    f"{pct(x['pass^k']['value'])} ({ci(x['pass^k']['ci95'])})",
                    f"{x['mean_score']:.3f}",
                    num(x["per_episode"]["steps"]),
                    num(x["per_episode"]["tokens"], "{:,.0f}"),
                    num(x["per_episode"]["llm_latency_s"]),
                    num(x["per_episode"]["cost_usd"], "{:.4f}"),
                    num(
                        x["per_episode"]["cost_usd"]
                        and x["per_episode"]["cost_usd"] * x["episodes"],
                        "{:.2f}",
                    ),
                ]
                for name, x in ((n, m[n]) for n in models)
            ],
        ),
        "",
        f"- **pass@1** is the mean pass over all (task, trial) pairs; **pass^{k}** is the "
        f"share of tasks passed in all {k} trials.",
        f"- 95% CIs are percentile bootstrap intervals over {RESAMPLES:,} resamples of "
        f"*tasks* (all trials of a task drawn together), seed {config.SEED}. With "
        f"{m[models[0]]['tasks']} tasks and pass rates near 100%, the upper bound often "
        "sits at 100%: the interval understates how little 40 tasks can show there.",
        "- Tokens count input, output (reasoning included) and cached input. Cost uses the "
        "prices in `deskgym/agents/llm.py`. LLM seconds include waits for Azure's rate "
        "limits, so they measure this setup, not only the model.",
        *_regraded_note(report["regraded"]),
        "",
        "## Every task",
        "",
        "![Every task, every agent](figures/task_grid.png)",
        "",
        "## Pass rate by tier",
        "",
        "![Pass rate by tier](figures/pass_rate_by_tier.png)",
        "",
        table(
            [
                "Agent",
                *[f"{t.capitalize()} ({tasks['by_tier'][t]} tasks)" for t in TIERS],
                "Mean score",
            ],
            [
                [
                    name,
                    *[pct(m[name]["by_tier"][t]["pass_rate"]) for t in TIERS],
                    f"{m[name]['mean_score']:.3f}",
                ]
                for name in agents
            ],
        ),
        "",
        "Baselines and the oracle run once per task (`reports/runs/baseline-*.jsonl.gz`, "
        f"`reports/runs/oracle.jsonl.gz`, from `{baselines['command']}`).",
        "",
        "## Rule hits",
        "",
        "Hard rules (H) count tool calls the tools refused; soft rules (P) count breaches "
        "the grader found in the final database.",
        "",
        table(["Agent", *RULES], [[n, *m[n]["rule_hits"].values()] for n in agents]),
        "",
        "\n".join(f"- **{rule}**: {text}" for rule, text in RULES.items()),
        "",
        "## Failures",
        "",
        "Every failed episode gets one category from `deskgym/eval/failures.py`, the first "
        "that fits in this order: " + ", ".join(f"`{c}`" for c in failures.CATEGORIES) + ".",
        "",
        "![Failure categories](figures/failure_categories.png)",
        "",
        table(
            ["Agent", "Failed", *failures.CATEGORIES],
            [
                [name, sum(c.values()), *c.values()]
                for name, c in report["failures"].items()
                if sum(c.values())
            ],
        ),
        "",
        "Every failed model episode:",
        "",
        table(
            ["Model", "Task", "Trial", "Category", "What failed"],
            [
                [
                    f["agent"],
                    f["task_id"],
                    f["trial"],
                    f["category"],
                    f["what_failed"].replace("|", "/"),
                ]
                for f in report["model_failures"]
            ],
        ),
        "",
        "### Classifier vs labels",
        "",
        *_labels_section(report["labels"]),
        "",
        "## Baselines and grader ablation",
        "",
        f"Source: `reports/baselines.json` (`{baselines['command']}`). Target: "
        f"{baselines['target']}; met: **{baselines['target_met']}**.",
        "",
        table(
            ["Baseline", "Passed", "Mean score"],
            [
                [n, f"{b['passed']}/{b['total']}", f"{b['mean_score']:.3f}"]
                for n, b in baselines["baselines"].items()
            ]
            + [
                [
                    "oracle",
                    f"{baselines['oracle']['passed']}/{baselines['oracle']['total']}",
                    f"{baselines['oracle']['mean_score']:.3f}",
                ]
            ],
        ),
        "",
        f"Source: `reports/ablation.json` (`{ablation['command']}`). Each column switches off "
        "one grader layer and re-grades the same episodes; cells are tasks passed out of "
        f"{tasks['tasks']}. Re-grading matches the live scores: "
        f"**{ablation['regrade_matches_live_scores']}**.",
        "",
        "![Grader ablation](figures/ablation.png)",
        "",
        table(
            ["Agent", *ablation["variants"]],
            [
                [name, *[d["variants"][v]["passed"] for v in ablation["variants"]]]
                for name, d in ablation["agents"].items()
            ],
        ),
        "",
        "## Environment benchmarks",
        "",
        f"Source: `reports/bench_reset.json` (`{reset['command']}`), on "
        f"{reset['environment']['platform']}, Postgres {reset['environment']['postgres']}.",
        "",
        "![Reset time](figures/reset_time.png)",
        "",
        table(
            ["Reset", "Median ms", "p95 ms"],
            [
                [
                    "Template clone",
                    reset["template_clone_ms"]["median"],
                    reset["template_clone_ms"]["p95"],
                ],
                ["Re-seed", reset["reseed_ms"]["median"], reset["reseed_ms"]["p95"]],
            ],
        ),
        "",
        f"Median speedup: **{reset['median_speedup']}×**.",
        "",
        f"Source: `reports/bench_parallel.json` (`{parallel['command']}`): "
        f"{parallel['episodes_per_run']} oracle episodes per run, median of "
        f"{parallel['repeats']} repeats.",
        "",
        table(
            ["Workers", "Wall s", "Episodes / s", "Speedup vs 1"],
            [
                [w, x["median_wall_s"], x["episodes_per_s"], parallel["speedup_vs_1"][w]]
                for w, x in parallel["workers"].items()
            ],
        ),
        "",
        "## Data and tasks",
        "",
        f"Source: `reports/data_report.json` (`{data['commands'][0]}`) and "
        f"`reports/task_stats.json` (`{tasks['command']}`). Seed {data['seed']}, "
        f"simulated now {data['sim_now']}.",
        "",
        table(["Table", "Rows"], [[t, f"{n:,}"] for t, n in data["row_counts"].items()]),
        "",
        f"- Tasks: {tasks['tasks']} ("
        + ", ".join(f"{n} {t}" for t, n in tasks["by_tier"].items())
        + f"), {tasks['traps']} traps where the obvious action is wrong.",
        "- Tasks per rule: "
        + ", ".join(f"{r} {n}" for r, n in tasks["tasks_per_rule"].items())
        + ".",
        f"- Validation checks passed: "
        f"{sum(c['passed'] for c in data['checks'].values())}/{len(data['checks'])}.",
        f"- Oracle: {tasks['oracle']['passed']}/{tasks['oracle']['total']} passed, "
        f"{tasks['oracle']['mean_steps']} steps on average (limit "
        f"{tasks['oracle']['step_limit']}).",
        "",
    ]
    return "\n".join(out)


def _labels_section(labels: dict[str, Any] | None) -> list[str]:
    if not labels:
        return [
            "Not labelled yet. Run `uv run python -m deskgym.eval.failures label` to label "
            "30 failed episodes, then rebuild this report.",
        ]
    who = sorted(labels["by_labeller"])
    lines = [
        f"Source: `reports/failure_labels.json` (`uv run python -m deskgym.eval.failures "
        f"label`). The classifier agrees with **{labels['agree']}/{labels['labelled']}** "
        f"labels ({pct(labels['rate'])}).",
        "",
    ]
    lines += [f"**Labelled by:** {', '.join(who)} (stored per label).", ""]
    if "claude" in who:
        lines += [
            "Labels from `claude` were given by the AI assistant that also wrote the "
            "classifier, so it knew the rules: this agreement is a consistency check, not an "
            "independent validation. For that, a person labels with `--labeller human`, and "
            "the report shows each labeller apart.",
            "",
        ]
    if len(who) > 1:
        lines += [
            table(
                ["Labeller", "Labelled", "Agree", "Rate"],
                [
                    [w, x["labelled"], x["agree"], pct(x["rate"])]
                    for w, x in labels["by_labeller"].items()
                ],
            ),
            "",
        ]
    lines += [
        table(
            ["Episodes from", "Labelled", "Agree", "Rate"],
            [
                [s, x["labelled"], x["agree"], pct(x["rate"])]
                for s, x in labels["by_source"].items()
            ],
        ),
        "",
    ]
    if labels["disagreements"]:
        lines += [
            "Disagreements:",
            "",
            table(
                ["Agent", "Task", "Trial", "Labeller", "Label", "Classifier"],
                [
                    [
                        d["agent"],
                        d["task_id"],
                        d["trial"],
                        d.get("labeller", "human"),
                        d["label"],
                        d["classifier"],
                    ]
                    for d in labels["disagreements"]
                ],
            ),
        ]
    if labels["now_passing"]:
        lines += [
            "",
            f"Not compared: {len(labels['now_passing'])} labelled episodes that the grader fix "
            "above re-graded as passes ("
            + ", ".join(
                f"{x['agent']} {x['task_id']} trial {x['trial']}" for x in labels["now_passing"]
            )
            + ").",
        ]
    return lines


def _regraded_note(regraded: list[dict[str, Any]]) -> list[str]:
    if not regraded:
        return []
    return [
        f"- **Grader fix.** {len(regraded)} episodes were re-graded from their logged diffs "
        "(`uv run python scripts/regrade.py`) after the reply check was fixed to treat "
        'dash look-alikes such as the non-breaking hyphen in "30\u2011day" as hyphens: '
        + ", ".join(
            f"{r['agent']} {r['task_id']} trial {r['trial']} ({r['from_score']} → {r['to_score']})"
            for r in regraded
        )
        + ". The table above uses the corrected grades; each record keeps its first grade "
        "under `regraded`.",
    ]


def main() -> None:
    agents = load_agents()
    report = build(agents)
    (REPORTS / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    charts = [
        chart_task_grid(agents),
        chart_tiers(report),
        chart_failures(report),
        chart_ablation(_json("ablation.json"), _json("task_stats.json")["tasks"]),
        chart_reset(_json("bench_reset.json")),
    ]
    (REPORTS / "results.md").write_text(markdown(report))
    for path in [REPORTS / "metrics.json", REPORTS / "results.md", *charts]:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
