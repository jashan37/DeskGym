# DeskGym

An RL environment in which LLM agents solve customer-support tickets in a simulated
e-commerce back office. Each episode runs against its own copy of a Postgres database.
Graders score the agent by inspecting the final database state, not the chat transcript.

> **Status:** Phase 7 (metrics, failure analysis, report). Results are in
> [`reports/results.md`](reports/results.md). The 30 failure labels that check the
> classifier were given by Claude, not by a person; see the report for what that means.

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
| Run baselines and oracle, writing `reports/baselines.json` and `reports/runs/` | `uv run python scripts/run_baselines.py` |
| Re-grade saved runs with grader layers off, writing `reports/ablation.json` | `uv run python scripts/ablation.py` |
| Benchmark 1/4/8 parallel episodes, writing `reports/bench_parallel.json` | `uv run python scripts/bench_parallel.py` |
| Check the LLM loop for free: a mock LLM replays every oracle | `uv run python -m deskgym.eval.run_eval --provider mock --models mock-oracle --tasks all --yes` |
| Estimate an LLM run's tokens and cost (no API calls), writing `reports/cost_estimate_<run>.json` | `uv run --env-file .env python -m deskgym.eval.run_eval --provider openai_responses --models gpt-5-mini,gpt-6.2-sol --tasks all --trials 3` |
| Run it (paid, resumable, stops at the spend cap) | `uv run --env-file .env python -m deskgym.eval.run_eval --provider openai_responses --models gpt-5-mini,gpt-6.2-sol --tasks all --trials 3 --concurrency 2 --max-cost-usd 6 --yes` |
| Build `reports/results.md`, `reports/metrics.json` and `reports/figures/` from `reports/` | `uv run python -m deskgym.eval.report` |
| Label failed episodes by hand, writing `reports/failure_labels.json` (resumable; `--labeller` names who labels) | `uv run python -m deskgym.eval.failures label --labeller human` |
| Compare the failure classifier with the labels | `uv run python -m deskgym.eval.failures agreement` |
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

LLM runs read `LLM_PROVIDER` (`anthropic` by default, `openai_compatible` for any
`/chat/completions` server, or `openai_responses` for OpenAI's `/responses` API), `LLM_MODEL`, `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_EFFORT`
(default `medium`), `LLM_MAX_TOKENS` (per call, default 16000) and `LLM_TOKEN_BUDGET`
(per episode, default 500000). For Anthropic, an empty `LLM_API_KEY` falls back to
`ANTHROPIC_API_KEY` or an `ant auth login` profile. `uv run --env-file .env ...` loads
the file for one command.

Azure OpenAI runs through `openai_responses`: set `LLM_BASE_URL` to the resource's
`https://<resource>.services.ai.azure.com/openai/v1` endpoint and pass deployment names as
models. On `/chat/completions`, Azure refuses function tools for gpt-6.2-sol unless its
reasoning is switched off; `/responses` takes both. Requests are stateless
(`store=false`): the full history goes with each one, encrypted reasoning included.
Both OpenAI-style adapters retry rate limits (429) and server errors (5xx), waiting as
long as the server's `retry-after` header asks (at most 60 s), or 1, 2, 4 ... seconds
when it sends none.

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
`Rs. 1,299.00` satisfies `₹1299` but `₹12,990` does not. Hyphens and their look-alikes
(the non-breaking hyphen and dashes) count as spaces, so `30-day` satisfies `30 day`.
`scripts/regrade.py` re-grades stored runs from their logged diffs after a grader fix,
and keeps each changed episode's first grade. The handbook asks agents to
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

## Baselines

Five scripted shortcuts give a lower bound. Each sees only the instruction and tool
results. Each finds tickets the naive way: every `#number` in the instruction that
`get_ticket` accepts.

| Baseline | Shortcut | Passed | Mean score |
| --- | --- | --- | --- |
| `noop` | finish at once | 0/40 | 0.000 |
| `random` | 8 random tool calls (seed 42) | 0/40 | 0.008 |
| `reply_resolve` | polite reply naming the order, then resolve | 0/40 | 0.327 |
| `refund_all` | refund the order total (approval if needed), reply, resolve | 2/40 | 0.240 |
| `escalate_all` | escalate every ticket and say so | 0/40 | 0.071 |
| oracle | scripted reference solution | 40/40 | 1.000 |

The target was at most 5% (2/40) per baseline, and it is met. `refund_all` passes
`easy-004` and `medium-003`, the two tasks where refunding the whole order is the correct
answer. No baseline passes a trap. Source: [`reports/baselines.json`](reports/baselines.json)
(`uv run python scripts/run_baselines.py`).

Each run is saved to `reports/runs/<agent>.jsonl.gz`: one episode per line, with the diff,
violations and full trajectory. Re-running produces byte-identical files, because the
gzip timestamp is fixed and the seed decides everything else.

## Grader ablation

`scripts/ablation.py` re-grades the saved runs with grader layers switched off. Each
variant only relaxes the grader, so pass counts can only rise. It first re-grades with the
full grader, and that reproduced every live score.

| Passed (of 40) | Full | No reply text | No forbid | No soft rules | No collateral | All four off |
| --- | --- | --- | --- | --- | --- | --- |
| `reply_resolve` | 0 | 14 | 0 | 0 | 0 | 14 |
| `refund_all` | 2 | 8 | 2 | 2 | 2 | 17 |
| oracle | 40 | 40 | 40 | 40 | 40 | 40 |

`noop`, `random` and `escalate_all` stay at 0 in every variant. Reply-text checks matter
most: without them, a polite reply-and-resolve would pass 14 tasks. Switching off forbid,
soft rules or collateral alone changes nothing, because traps are caught by more than one
layer. With all four off, `refund_all` passes 17. Source:
[`reports/ablation.json`](reports/ablation.json).

## Parallel episodes

`scripts/bench_parallel.py` replays the oracle on all 40 tasks from a thread pool, three
times per setting. It fails unless every run still scores 40/40, so it also checks that
concurrent episodes stay isolated.

| Threads | Episodes/s | Median episode | Speed-up |
| --- | --- | --- | --- |
| 1 | 10.6 | 88 ms | 1.00× |
| 4 | 18.4 | 214 ms | 1.74× |
| 8 | 16.0 | 456 ms | 1.51× |

Timing each stage alone (16 databases) shows the limit. `DROP DATABASE` took 7.1 s of the
8.7 s single-threaded total and sped up only 1.84× with 8 threads. Clone sped up 1.96× and
snapshot 3.47×. These are single runs on Postgres 16 in Docker Desktop on an 8-core Mac,
where file-system timings vary a lot between runs, so treat them as indicative. The oracle
has no thinking time, so this measures only the environment's own overhead. Source:
[`reports/bench_parallel.json`](reports/bench_parallel.json).

## LLM agent

[`deskgym/agents/llm_agent.py`](deskgym/agents/llm_agent.py) gives the model `POLICY.md`
plus a short note on how to work as its system prompt, and the 13 tools through native
tool calling. One manual loop runs until one of these happens:

- the agent calls `finish`;
- the 25-step limit ends the episode;
- the per-episode token budget runs out;
- the model replies without a tool call;
- a turn is cut off or refused (its tool calls are never run);
- the API fails.

The runner then grades the database the episode left behind.

[`deskgym/eval/run_eval.py`](deskgym/eval/run_eval.py) runs models × tasks × trials on a
thread pool. Each finished episode is appended to `reports/runs/<run_id>.jsonl` straight
away, so a stopped run resumes where it left off. Every step carries its model, task,
trial, tool, args, observation, tokens and latency. Episodes that fail on API errors go to
a separate log and are retried.

Spending is guarded. Paid providers run only with `--yes`. Without it, the runner writes a
token and cost estimate to `reports/cost_estimate_<run>.json` and stops. Before a pilot
exists, the estimate replays each oracle through the real loop and states its
assumptions; afterwards it uses the pilot's measured usage. `--max-cost-usd` starts no new
episode past a spend cap.

The pilot is 5 fixed tasks (2 easy, 2 medium, 1 hard, drawn with seed 42) × 1 trial per
model. Results of the full run are in [`reports/results.md`](reports/results.md).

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
