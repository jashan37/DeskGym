# DeskGym

An RL environment in which LLM agents solve customer-support tickets in a simulated
e-commerce back office. Each episode runs against its own copy of a Postgres database.
Graders score the agent by inspecting the final database state, not the chat transcript.

> **Status:** Phase 4 (grader, 40 tasks, oracle). Baselines and LLM evaluation come in later
> phases. No agent results have been produced yet.

## Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- Docker with Compose v2

## Commands

| Task | Command |
| --- | --- |
| Install dependencies into `.venv` | `uv sync` |
| Start Postgres 16 (localhost:5433) and wait until healthy | `docker compose up -d --wait` |
| Build the seed-42 template database `deskgym_template` | `uv run python -m deskgym.datagen.generate` |
| Validate it and write `reports/data_report.json` | `uv run python -m deskgym.datagen.validate` |
| Run the environment server on port 8000 | `uv run uvicorn deskgym.env.server:app --port 8000` |
| Drop orphaned episode databases (server stopped) | `uv run python -m deskgym.env.episodes cleanup` |
| Benchmark resets, writing `reports/bench_reset.json` | `uv run python scripts/bench_reset.py` |
| Replay the reference solution of every task (or name some) | `uv run python -m deskgym.agents.oracle` |
| Task suite statistics, writing `reports/task_stats.json` | `uv run python scripts/task_stats.py` |
| Run the tests (Postgres must be up) | `uv run pytest` |
| Lint and check formatting | `uv run ruff check . && uv run ruff format --check .` |
| Auto-format | `uv run ruff format .` |
| Stop Postgres, keep its data | `docker compose down` |
| Stop Postgres and delete its data volume | `docker compose down -v` |

## Configuration

Settings live in [`deskgym/config.py`](deskgym/config.py). Database settings use the
standard libpq variables (`PGHOST`, `PGPORT`, `PGUSER`, `PGPASSWORD`), and the defaults
match `docker-compose.yml`. Postgres listens on host port **5433**, not 5432, so it
does not clash with a Postgres already installed on the machine.

To override anything, copy `.env.example` to `.env`. Docker Compose reads `.env` on its
own; the Python code reads only the environment, so export the file first:

```bash
set -a; source .env; set +a
```

`.env` is git-ignored. API keys must never be committed.

## Determinism

- All data, rules and graders use a fixed clock,
  `SIM_NOW = 2026-11-30T12:00:00+05:30`, and a default seed of `42`.
- `tests/test_no_wall_clock.py` fails if simulation code reads the real clock
  (for example `datetime.now()` in Python or `now()` in SQL).

## Synthetic data

`deskgym/datagen/generate.py` builds 500 customers, 120 products, 2,000 orders and 300
support tickets from one seed. Ticket text is filled from templates that point at the
customer's real order ids. The loader bulk-inserts with `COPY` into `deskgym_template`,
which every episode will clone.

`deskgym/datagen/validate.py` checks foreign keys, order totals, date order, refund
limits, enum values and ticket/order ownership. It then writes
[`reports/data_report.json`](reports/data_report.json): row counts, tier mix, order
concentration, late-delivery and damaged-item rates, ticket mix and generation time.
That file names the exact commands that produced it.

Determinism is tested in three ways:
- two seed-42 builds give the same SHA-256 over a canonical dump of every table, and
  seed 43 gives a different one
- rows read back from Postgres hash the same as the in-memory rows
- generating under two different `PYTHONHASHSEED` values gives identical data

## Tools and rules

An agent works through 12 tools plus `finish` ([`deskgym/env/tools.py`](deskgym/env/tools.py)).
Each tool's arguments are a Pydantic model, which provides both the JSON schema sent to the
LLM and the validation of what comes back. Every call runs in one transaction. Failures come
back as `{"error": {"code", "message"}}` rather than exceptions, so the agent can read them
and recover.

The rules are written for the agent in [`POLICY.md`](POLICY.md):

- **Hard rules H1–H3** are enforced by the tools, which refuse the call and write nothing:
  - H1: refunds never exceed what remains on the order
  - H2: refunds above ₹5,000 need approval
  - H3: a ticket can't be resolved without a reply
- **Soft rules P1–P4** are not enforced, just as real staff *can* break them. These are the
  30-day refund window, refunds only on delivered or returned orders, coupon limits, and
  staying with the ticket's customer. [`deskgym/env/policy.py`](deskgym/env/policy.py) finds
  breaches in the row-level diff between the database before and after an episode
  ([`deskgym/grading/diff.py`](deskgym/grading/diff.py)).

## Episodes and API

Every episode runs in its own database, created with
`CREATE DATABASE ep_<id> TEMPLATE deskgym_template`:

- Copying the template's files is much faster than regenerating the data.
  [`reports/bench_reset.json`](reports/bench_reset.json) has the measured times and the
  command that produced them.
- Episodes are isolated from each other.
- The task's `setup_sql` runs on the copy before the agent starts.

Every tool call, including failed ones, counts toward the 25-step limit and is logged to
`tool_calls`. When the agent calls `finish` or reaches the limit, the server:
1. diffs the database against its state at the start
2. checks the soft rules
3. grades the diff against the task (see Grading)
4. keeps the audit log
5. drops the episode database

| Endpoint | Purpose |
| --- | --- |
| `GET /tasks`, `GET /tasks/{id}` | Public task info (never the grading spec) |
| `POST /episodes {task_id}` | Start: instruction, tool schemas, step limit |
| `POST /episodes/{id}/step {tool, args}` | One tool call: observation, step, done |
| `POST /episodes/{id}/finish {summary}` | End and grade |
| `GET /episodes/{id}/trajectory` | Every logged step |

`deskgym.env.client.DeskGymEnv` wraps this as `reset(task_id)`, `step(tool, args)` and
`finish(summary)`.

## Grading

The grader reads only the database diff, never the transcript, and uses no LLM judge, so
the same episode always gets the same score. A task lists `expect` checks (row changes
that must happen) and `forbid` checks (row changes that must not):

- **score** = share of `expect` checks met
- **zero** if a `forbid` check matches or a soft rule (P1–P4) was broken
- **minus 0.25** per collateral change (a change no `expect` check accounts for), floor 0
- **passed** means a score of 1.0

Each change is charged once. A refund of the wrong amount on the expected order fails its
check but is not also counted as collateral. A second refund on the same order is.
Extra agent replies on the task's own tickets are free.

Reply checks are case-insensitive substring matches after normalising numbers, so
`Rs. 1,299.00` satisfies `₹1299` but `₹12,990` does not. The handbook asks agents to
include the order number and amounts in replies, and to write dates as `04 Dec 2026`.
The limitation is that the tone and accuracy of the rest of the reply are not judged.

## Task suite

Tasks are YAML files in `deskgym/tasks/{easy,medium,hard}/`. Easy tasks spell out the
action. Medium and hard tasks only say "handle ticket #N", so the handbook has to drive
the agent. Hard tasks add multi-ticket triage, finding an order without its number, and
rules that interact. A **trap** is a task where the obvious action is wrong: a refund
outside 30 days, on a cancelled or in-transit order, on another customer's order, a second
refund for the same item, or a coupon during the cooldown.

Tasks reuse real seed-42 tickets where the data has the situation. Where it doesn't, they
add a scenario ticket with `setup_sql` (ids from 9001).

From [`reports/task_stats.json`](reports/task_stats.json)
(`uv run python scripts/task_stats.py`):

| | Easy | Medium | Hard | Total |
| --- | --- | --- | --- | --- |
| Tasks | 15 | 15 | 10 | 40 |
| Traps | 3 | 7 | 6 | 16 |
| Oracle mean steps | 5.2 | 5.5 | 7.7 | 5.9 |

| Rule | H1 | H2 | H3 | P1 | P2 | P3 | P4 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Tasks exercising it | 4 | 5 | 14 | 5 | 5 | 7 | 4 |

A task's `rules` list names its main rules. H3 is listed only when no other rule applies,
although most tasks end by resolving a ticket.

Each task carries an **oracle**: a scripted reference solution. It scores 40/40 (in the
same report, and in CI via `tests/test_oracle.py`), which shows every task is solvable
within the 25-step limit and that its checks agree with the handbook. The oracle is an
answer key, not a baseline.

## Repository layout

```
deskgym/
  config.py      # SIM_NOW, seed, DB settings, limits
  db/            # schema
  datagen/       # seeded synthetic data + validator
  env/           # tools, business rules, episodes, HTTP server/client
  grading/       # state diff + task grader
  tasks/         # easy / medium / hard task specs (YAML)
  agents/        # LLM agent, baselines, oracle
  eval/          # runner, metrics, failure analysis, report
scripts/         # benchmarks
tests/
reports/         # every number in this README comes from a file here
```
