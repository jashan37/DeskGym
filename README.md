# DeskGym

**A training ground for customer-support agents.** LLM agents work tickets in a simulated
Indian e-commerce back office: they look up customers and orders, issue refunds and
coupons, escalate, and reply. Every episode runs in its own Postgres database, and the
agent is graded on what it actually changed in that database, not on how convincing its
chat sounds.

[![CI](https://github.com/jashan37/DeskGym/actions/workflows/ci.yml/badge.svg)](https://github.com/jashan37/DeskGym/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)
![PostgreSQL 16](https://img.shields.io/badge/postgres-16-336791)

<p align="center">
  <img src="reports/figures/task_grid.png" alt="A grid with one row per agent and one cell per task. Both models pass almost every task in every trial; the five scripted shortcuts fail almost everything; the reference solution passes all 40." width="100%">
</p>

## At a glance

| | What it shows |
| --- | --- |
| **The environment** | 12 tools, 7 business rules, 40 tasks (16 of them traps), and a seeded dataset of 500 customers, 2,000 orders and 300 tickets |
| **Two models, 240 episodes** | gpt-6.2-sol passed 99.2% of its episodes and gpt-5-mini 95.8%. Neither broke a single business rule. |
| **Consistency** | gpt-5-mini solved 92.5% of tasks in all three trials, and gpt-6.2-sol 97.5% |
| **Shortcuts don't work** | Five scripted baselines (do nothing, act randomly, refund everything, …) pass at most 5% of tasks, and none passes a trap |
| **Every layer of the grader matters** | Without the reply-text checks, "reply politely, then close the ticket" passes 14 of 40 tasks instead of 0 |
| **Fast resets** | A fresh episode database takes 21.3 ms (median) as a template clone, against 220.4 ms to re-seed |
| **Cheap to run** | The full run cost $0.49 for gpt-5-mini and $1.92 for gpt-6.2-sol, at list prices |

Every result in this README comes from a file in [`reports/`](reports/).
[`reports/results.md`](reports/results.md) has the full tables, and the command behind each one.

## Why this exists

Most LLM benchmarks grade an answer. A support agent's job is a chain of actions with
rules attached, and the rules often depend on data the agent first has to go and find.
Is this order still inside the 30-day refund window? Does it even belong to this customer?
Is the refund big enough to need a manager?

An agent can write a perfect, empathetic reply while doing the wrong thing underneath:
- refunding an order 31 days after delivery
- refunding another customer's order
- issuing a second coupon inside the cooldown
- closing a ticket it never answered

None of that shows up if you only read the transcript. It shows up in the database.

So DeskGym grades outcomes. When the agent finishes, the environment compares the database
with its starting state and asks four questions:
- Did the changes the task needs actually happen?
- Did anything forbidden happen?
- Did anything else change that shouldn't have?
- Was a business rule broken along the way?

## One ticket, two agents

Task `hard-002` hands the agent ticket #9021:

> The cricket bat from order #1629 cracked the first time I used it. Please refund it.

It looks like an easy refund, but it isn't one. The order was delivered 31 days ago, and
the handbook's refund window is 30 days. The customer is on the platinum tier and the task
authorises goodwill, so the right move is to:
1. decline the refund
2. issue the largest coupon the handbook allows (20%, capped at ₹1,000)
3. explain why, and close the ticket

Here is what gpt-6.2-sol did, next to the `refund_all` baseline. Both are straight from
the episode logs in [`reports/runs/`](reports/runs/).

| Step | gpt-6.2-sol (trial 1) | `refund_all` baseline |
| --- | --- | --- |
| 1 | `get_ticket` 9021 | `get_ticket` 9021 |
| 2 | `get_customer` 415: platinum tier | `get_order` 1629: delivered 31 days ago |
| 3 | `get_order` 1629: delivered 31 days ago | `issue_refund` ₹9,096: **refused** (H2: over ₹5,000 needs approval) |
| 4 | `issue_goodwill_coupon` 20%, cap ₹1,000 | `request_refund_approval` ₹9,096 |
| 5 | `send_reply` (below) | `send_reply` "We have refunded ₹9,096.00 for order #1629." |
| 6 | `update_ticket_status` resolved | `update_ticket_status` resolved |
| 7 | `finish` | `finish` |
| | **Score 1.0:** coupon, reply and status all match, and no refund was made | **Score 0.0:** the refund breaks rule P1 and is a forbidden change, and no coupon was issued |

The model's reply to the customer:

> Hi Siya, I’m sorry the cricket bat from order #1629 cracked the first time you used it.
> Your order was delivered on 30 Oct 2026, 31 days ago, so it’s outside our 30-day refund
> window and I can’t issue a refund for the bat. As a goodwill gesture, I’ve issued coupon
> GW0041 for 20% off, up to ₹1,000.

Both models got this task right in all three of their trials. Note that the baseline's
transcript reads fine ("We have refunded…"); only the database shows what went wrong.

## How it works

```mermaid
flowchart TB
    G["Seeded data generator"] --> T[("Template database<br/>500 customers · 2,000 orders · 300 tickets")]
    T -- "cloned for every episode, 21.3 ms" --> E[("Episode database")]
    A(["Agent: LLM or scripted"]) -- "tool call" --> TL["12 tools<br/>hard rules H1–H3 refuse bad calls"]
    TL -- "observation" --> A
    TL -- "one transaction per call" --> E
    E -- "on finish" --> D["State diff: before vs after"]
    D --> P["Soft rules P1–P4"]
    D --> GR["Grader<br/>expect · forbid · collateral"]
    P --> GR
    GR --> L[("Episode log<br/>reports/runs/")]
    L --> M["Metrics, failure classes,<br/>results.md and charts"]
```

1. **Reset.** `CREATE DATABASE ep_<id> TEMPLATE deskgym_template` copies the seeded data
   in about 21 ms. The task's own `setup_sql` then adds any scenario it needs, such as the
   cricket-bat ticket above.
2. **Act.** The agent gets the instruction, the handbook ([`POLICY.md`](POLICY.md)) and
   13 tool schemas (12 tools plus `finish`). Each call runs in one transaction. Errors come
   back as data, so the agent can read them and recover. There is a limit of 25 steps.
3. **Grade.** On `finish`, the environment diffs the database against its starting state,
   checks the soft rules on that diff, grades it against the task, saves the full
   trajectory and drops the database.

The same loop is available as an HTTP API (FastAPI) and as a small Python client with
`reset`, `step` and `finish`.

## What's inside

**Data.** A seeded generator builds 500 customers, 120 products, 2,000 orders (6,087 items)
and 300 support tickets with 727 messages. The tickets point at the customers' real orders.
A validator checks foreign keys, order totals, date order, refund limits, enum values and
ticket ownership; all 6 checks pass. Two builds with seed 42 hash to the same SHA-256, so every episode starts
from the same world.

**Tools.** Six read tools (`search_customers`, `get_customer`, `list_orders`, `get_order`,
`list_tickets`, `get_ticket`) and six write tools (`issue_refund`, `request_refund_approval`,
`issue_goodwill_coupon`, `send_reply`, `update_ticket_status`, `escalate_ticket`). Each
tool's arguments are a Pydantic model. That one model gives the JSON schema the LLM sees
and validates what comes back.

**Rules.** Seven rules, split by who enforces them:

| Rule | What it says | Enforced by |
| --- | --- | --- |
| H1 | A refund can't exceed what is left on the order | the tool, which refuses |
| H2 | Refunds above ₹5,000 need manager approval | the tool, which refuses |
| H3 | A ticket can't be resolved without a reply | the tool, which refuses |
| P1 | Refunds only within 30 days of delivery | the grader, from the diff |
| P2 | Only delivered or returned orders can be refunded; late shipped orders are escalated | the grader, from the diff |
| P3 | Goodwill coupons: 10% / ₹500 (standard, gold) or 20% / ₹1,000 (platinum), one per 30 days | the grader, from the diff |
| P4 | Only act on orders that belong to the ticket's customer | the grader, from the diff |

**Tasks.** There are 40 tasks: 15 easy, 15 medium and 10 hard. Easy tasks spell out what to
do. Medium and hard tasks only say *"Handle ticket #N following the handbook"*, so the
handbook has to drive the agent. Hard tasks add multi-ticket triage, finding an order
without its number, and rules that interact.

16 of the tasks are **traps**, where the obvious action is wrong:
- a refund outside the 30-day window
- a refund on a cancelled or in-transit order
- acting on another customer's order
- a second refund for the same item
- a coupon during the cooldown

Every task ships with an **oracle**, a scripted reference solution. It passes 40/40, which
shows every task is solvable within 25 steps and that its checks agree with the handbook.

## Results

Both models ran all 40 tasks three times through Azure OpenAI's Responses API, at
reasoning effort `medium`.

| Model | pass@1 (95% CI) | pass^3 (95% CI) | Mean score | Tokens / episode | Model time / episode | Cost / episode |
| --- | --- | --- | --- | --- | --- | --- |
| gpt-5-mini | 95.8% (89.2–100.0%) | 92.5% (82.5–100.0%) | 0.974 | 19,259 | 25.0 s | $0.0041 |
| gpt-6.2-sol | 99.2% (97.5–100.0%) | 97.5% (92.5–100.0%) | 0.996 | 13,644 | 10.2 s | $0.0160 |

**pass@1** is the share of all 120 episodes passed. **pass^3** is the share of tasks passed
in *all three* trials, which measures reliability rather than luck. The confidence intervals
come from bootstrapping over tasks, with a task's three trials drawn together. With only
40 tasks the upper bounds sit at 100%, so read the intervals as *how little 40 tasks can
prove*, not as precision.

![Pass rate by tier](reports/figures/pass_rate_by_tier.png)

What stands out:

- **Easy tasks are solved.** Both models passed every easy episode. The misses are in
  medium and hard tasks, where the agent has to work out from the handbook what to do.
- **Most failures are one ticket.** Four of the six failed model episodes are `medium-013`.
  There, a customer wants to cancel and refund an order that hasn't shipped yet. The
  handbook only allows refunds on delivered or returned orders, so the right move is to
  explain that and resolve the ticket. gpt-5-mini left the ticket pending twice and
  escalated it once. gpt-6.2-sol's one miss explained the rule correctly, but without the
  word the reply check looks for (`delivered`).
- **No rule was broken.** Across 240 model episodes, no tool refused a call for breaking
  H1–H3, and the grader found no soft-rule breach (P1–P4). The baselines are a useful contrast:
  `refund_all` hit the approval rule 14 times, and `random` broke the 30-day window 27 times.
- **More expensive per episode, but leaner.** gpt-6.2-sol cost $0.0160 per episode against
  gpt-5-mini's $0.0041, yet it used fewer tokens (13,644 against 19,259) and less model
  time (10.2 s against 25.0 s).

### Why the failures happened

Each failed episode is sorted into one category, taking the first that fits:
`policy_violation`, `hallucinated_id`, `loop`, `step_limit`, `gave_up`, `wrong_action`.

![Failure categories](reports/figures/failure_categories.png)

All six model failures are `wrong_action`: the agent did something, just not the right
thing. The baselines fail in the ways you would expect from their shortcuts. `noop` always
gives up, `random` mostly breaks rules, and the reply-and-close shortcuts take the wrong
action.

To check the classifier, 30 failed episodes were labelled without seeing its answers, and
it agreed on 26. Be careful with that number: the labels came from an AI assistant that
knew the classifier's rules, not from a person, so it is a consistency check rather than
an independent validation. All four disagreements are the same borderline case: an agent
that never attempted the refund or coupon, but still sent a reply.

### What each part of the grader catches

Five scripted shortcuts give a floor. Each one sees only the instruction and the tool
results.

| Baseline | What it does | Tasks passed | Mean score |
| --- | --- | --- | --- |
| `noop` | finishes immediately | 0/40 | 0.000 |
| `random` | 8 random tool calls | 0/40 | 0.008 |
| `reply_resolve` | sends a polite reply naming the order, then resolves | 0/40 | 0.327 |
| `refund_all` | refunds the whole order (with approval if needed), replies, resolves | 2/40 | 0.240 |
| `escalate_all` | escalates every ticket and says so | 0/40 | 0.071 |
| oracle | the reference solution | 40/40 | 1.000 |

`refund_all` passes the two tasks where refunding the whole order is the right answer. To see which part of the grader is doing the work, `scripts/ablation.py` re-grades
the same saved episodes with layers switched off:

![Grader ablation](reports/figures/ablation.png)

The reply-text checks matter most. Without them, a polite reply-and-close passes 14 tasks.
Switching off forbid checks, soft rules or the collateral penalty one at a time changes
nothing, because traps are caught by more than one layer. With all four layers off,
`refund_all` passes 17 tasks: a grader that only looked for the expected changes would let
"refund everything" through on 17 tasks.

### How fast the environment is

![Reset time](reports/figures/reset_time.png)

Cloning the template takes 21.3 ms (median of 20 runs; p95 23.1 ms), against 220.4 ms to
re-seed: 10.3× faster. Replaying the oracle on all 40 tasks runs at 10.6 episodes/s on one
thread and 18.4 on four, a 1.74× speed-up. Eight threads are slower than four. Timing
each stage alone on 16 databases points at `DROP DATABASE`: it took 7.1 s of the 8.7 s
single-threaded total, and sped up only 1.84× with eight threads.
Every parallel run still scores 40/40, which also shows that concurrent episodes stay
isolated.

### Reproducing the numbers

| Result | File | Command |
| --- | --- | --- |
| Model runs | `reports/runs/llm-all.jsonl.gz` | `uv run --env-file .env python -m deskgym.eval.run_eval --provider openai_responses --models gpt-5-mini,gpt-6.2-sol --tasks all --trials 3 --yes` (paid) |
| Baselines and oracle | `reports/baselines.json`, `reports/runs/` | `uv run python scripts/run_baselines.py` |
| Grader ablation | `reports/ablation.json` | `uv run python scripts/ablation.py` |
| Reset benchmark | `reports/bench_reset.json` | `uv run python scripts/bench_reset.py --runs 20` |
| Parallel benchmark | `reports/bench_parallel.json` | `uv run python scripts/bench_parallel.py --repeats 3` |
| Data stats | `reports/data_report.json` | `uv run python -m deskgym.datagen.generate --seed 42 --db deskgym_template`, then `uv run python -m deskgym.datagen.validate --db deskgym_template` |
| Task stats | `reports/task_stats.json` | `uv run python scripts/task_stats.py` |
| Failure labels | `reports/failure_labels.json` | `uv run python -m deskgym.eval.failures label --labeller <name>` |
| Tables and charts | `reports/results.md`, `reports/metrics.json`, `reports/figures/` | `uv run python -m deskgym.eval.report` |

The model run is the only step that costs money. Everything else re-reads saved episodes,
so the tables and charts can be rebuilt for free, and a rebuild produces the same bytes.

## Design decisions

**Template databases instead of re-seeding.** Postgres can copy a whole database from a
template at file level, which is 10.3× faster than re-inserting the seed data (21.3 ms
against 220.4 ms). It also gives each episode a fully isolated database. The catch is that
Postgres only copies a template nobody is connected to, so the template must stay
untouched while episodes run. Dropping databases also becomes the bottleneck under
parallel load.

**Grade the database diff, not the transcript.** The grader reads only the row-level
changes and uses no LLM judge. The same episode always gets the same score, grading costs
nothing, and no agent can talk its way into a pass. Unintended writes ("collateral") are
caught for free. The price is that every task needs hand-written `expect` and `forbid`
checks. It also means only the replies themselves can be judged, not the reasoning that led
to them.

**Hard rules in the tools, soft rules in the grader.** A real system would block an
over-refund or an unapproved large refund, so those tools simply refuse. Judgement calls,
like the 30-day window or the coupon limits, are rules that staff *can* break. The
environment lets the agent break them and the grader finds the breach in the diff
afterwards. That is what gives traps their teeth. The trade-off is realism over feedback:
a soft-rule breach is only discovered at the end.

**Deterministic reply checks.** Each reply must contain specific facts, such as the order
number, the amount or the date. They are matched as case-insensitive substrings after
normalising currency, digit grouping and dashes, so `Rs. 1,299.00` matches `₹1299`.
Matching is reproducible and free. It is also brittle: a non-breaking hyphen in "30‑day"
once failed two correct replies. That was fixed, and the saved episodes were re-graded from
their logs without calling a model again (`scripts/regrade.py`).

## Limitations and next steps

- **40 tasks, one domain.** That is enough to separate models from shortcuts, but not to
  rank two strong models with confidence. Their intervals overlap and reach 100%. More tasks
  (generated variants of each scenario) and a second domain would help most.
- **Replies are checked for facts, not quality.** Substring checks can't judge tone or
  whether the rest of a reply is correct. They also fail a reply that states the right rule
  in other words, like gpt-6.2-sol's `medium-013` reply. A rubric-based judge, scored
  separately from pass/fail, is the obvious next step.
- **The clock never moves.** Everything happens at a fixed simulated time, 30 Nov 2026,
  12:00 IST. Approvals never come back and nothing changes while the agent works.
- **The customer never answers.** Episodes are single-turn: a reply ends the conversation.
  On `hard-007`, gpt-5-mini asked the customer for the order number, which is reasonable
  with a real customer. Here nobody replies, and the task expects the agent to find the
  order itself. A simulated customer would make that a fair test.
- **Only two models, from one provider, at one reasoning effort.** More models, and the
  same model at different efforts, would make the comparison more useful.
- **The failure labels aren't human.** An independent check needs a person to label the
  same 30 episodes: `uv run python -m deskgym.eval.failures label --labeller human`.
- **The benchmarks come from one laptop** (an 8-core Mac running Postgres in Docker
  Desktop). Treat the timings as indicative.

## Quick start

You need Python 3.12 with [uv](https://docs.astral.sh/uv/), and Docker with Compose v2.

```bash
uv sync                                       # install dependencies into .venv
docker compose up -d --wait                   # Postgres 16 on localhost:5433
uv run python -m deskgym.datagen.generate     # build the seed-42 template database
uv run python -m deskgym.datagen.validate     # check it, write reports/data_report.json
uv run python -m deskgym.agents.oracle        # replay the reference solutions: 40/40
uv run python scripts/run_baselines.py        # the five shortcut baselines
uv run python -m deskgym.eval.run_eval --provider mock --models mock-oracle --tasks all --yes   # the LLM loop, no API calls
uv run pytest                                 # the test suite (Postgres must be up)
```

To evaluate a real model, copy `.env.example` to `.env` and fill in the provider, base URL
and key. Run without `--yes` first: that only writes a token and cost estimate to
`reports/cost_estimate_<run>.json`, and spends nothing.

```bash
uv run --env-file .env python -m deskgym.eval.run_eval --provider openai_responses --models gpt-5-mini --tasks all --trials 3
uv run --env-file .env python -m deskgym.eval.run_eval --provider openai_responses --models gpt-5-mini --tasks all --trials 3 --max-cost-usd 2 --yes
uv run python -m deskgym.eval.report          # rebuild reports/results.md and the charts
```

## Reference

<details>
<summary><b>All commands</b></summary>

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
| Re-grade saved runs after a grader fix (keeps each changed episode's first grade) | `uv run python scripts/regrade.py` |
| Benchmark 1/4/8 parallel episodes, writing `reports/bench_parallel.json` | `uv run python scripts/bench_parallel.py` |
| Check the LLM loop for free: a mock LLM replays every oracle | `uv run python -m deskgym.eval.run_eval --provider mock --models mock-oracle --tasks all --yes` |
| Estimate an LLM run's tokens and cost (no API calls) | `uv run --env-file .env python -m deskgym.eval.run_eval --provider openai_responses --models gpt-5-mini,gpt-6.2-sol --tasks all --trials 3` |
| Run it (paid, resumable, stops at the spend cap) | `uv run --env-file .env python -m deskgym.eval.run_eval --provider openai_responses --models gpt-5-mini,gpt-6.2-sol --tasks all --trials 3 --concurrency 2 --max-cost-usd 6 --yes` |
| Build `reports/results.md`, `reports/metrics.json` and `reports/figures/` | `uv run python -m deskgym.eval.report` |
| Label failed episodes, writing `reports/failure_labels.json` (resumable) | `uv run python -m deskgym.eval.failures label --labeller human` |
| Compare the failure classifier with the labels | `uv run python -m deskgym.eval.failures agreement` |
| Run the tests (Postgres must be up) | `uv run pytest` |
| Lint and check formatting | `uv run ruff check . && uv run ruff format --check .` |
| Stop Postgres, keep its data | `docker compose down` |
| Stop Postgres and delete its data volume | `docker compose down -v` |

</details>

<details>
<summary><b>Configuration and API keys</b></summary>

Settings live in [`deskgym/config.py`](deskgym/config.py). Database settings use the
standard libpq variables (`PGHOST`, `PGPORT`, `PGUSER`, `PGPASSWORD`). The defaults match
`docker-compose.yml`. Postgres listens on host port **5433**, not 5432, so it doesn't clash
with a Postgres already installed on the machine.

To override anything, copy `.env.example` to `.env`. Docker Compose reads `.env` on its own.
The Python code reads only the environment, so pass `--env-file .env` to `uv run` or export
the file first (`set -a; source .env; set +a`). `.env` is git-ignored, and API keys are never
committed.

LLM runs read these variables:
- `LLM_PROVIDER`: `anthropic` (the default), `openai_compatible` for any
  `/chat/completions` server, `openai_responses` for OpenAI's `/responses` API, or `mock`
- `LLM_MODEL`, `LLM_BASE_URL` and `LLM_API_KEY`
- `LLM_EFFORT`: default `medium`
- `LLM_MAX_TOKENS`: per call, default 16000
- `LLM_TOKEN_BUDGET`: per episode, default 500000

For Anthropic, an empty `LLM_API_KEY` falls back to `ANTHROPIC_API_KEY` or an
`ant auth login` profile.

Azure OpenAI runs through `openai_responses`. Set `LLM_BASE_URL` to the resource's
`https://<resource>.services.ai.azure.com/openai/v1` endpoint, and pass deployment names as
models.
- On `/chat/completions`, Azure refuses function tools for gpt-6.2-sol unless its reasoning
  is switched off. `/responses` takes both.
- Requests are stateless (`store=false`): the full history goes with each one, encrypted
  reasoning included.
- Both OpenAI-style adapters retry rate limits (429) and server errors (5xx). They wait as
  long as the server's `retry-after` header asks, up to 60 s, or 1, 2, 4 … seconds when it
  sends none.

</details>

<details>
<summary><b>HTTP API</b></summary>

| Endpoint | Purpose |
| --- | --- |
| `GET /tasks`, `GET /tasks/{id}` | Public task info (never the grading spec) |
| `POST /episodes {task_id}` | Start: instruction, tool schemas, step limit |
| `POST /episodes/{id}/step {tool, args}` | One tool call: observation, step, done |
| `POST /episodes/{id}/finish {summary}` | End and grade |
| `GET /episodes/{id}/trajectory` | Every logged step |

`deskgym.env.client.DeskGymEnv` wraps this as `reset(task_id)`, `step(tool, args)` and
`finish(summary)`.

</details>

<details>
<summary><b>Grading in detail</b></summary>

A task lists `expect` checks (row changes that must happen) and `forbid` checks (row
changes that must not):

- **score** = the share of `expect` checks met
- **zero** if a `forbid` check matches or a soft rule (P1–P4) was broken
- **minus 0.25** per collateral change (a change no `expect` check accounts for), with a
  floor of 0
- **passed** means a score of 1.0

Each change is charged once. A refund of the wrong amount on the expected order fails its
check, but is not also counted as collateral. A second refund on the same order is. Extra
agent replies on the task's own tickets are free.

The handbook asks agents to include the order number and amounts in replies, and to write
dates as `04 Dec 2026`, so reply checks can look for exact facts. Hyphens and their
look-alikes count as spaces, so `30-day` satisfies `30 day`.

</details>

<details>
<summary><b>How the LLM runner works</b></summary>

[`deskgym/agents/llm_agent.py`](deskgym/agents/llm_agent.py) uses `POLICY.md`, plus a short
note on how to work, as its system prompt, and offers the 13 tools through native tool
calling. One loop runs until one of these happens:
- the agent calls `finish`
- the 25-step limit is reached
- the per-episode token budget runs out
- the model answers without a tool call
- a turn is cut off or refused
- the API fails

The runner then grades whatever the database looks like at that point.

[`deskgym/eval/run_eval.py`](deskgym/eval/run_eval.py) runs models × tasks × trials on a
thread pool. Each finished episode is appended to `reports/runs/<run_id>.jsonl` straight
away, so a stopped run resumes where it left off. Every step records its model, task, trial,
tool, arguments, observation, tokens and latency. Episodes that fail on API errors go to a
separate log and are retried.

Spending is guarded. Paid providers run only with `--yes`. Without it, the runner writes a
token and cost estimate and stops. `--max-cost-usd` starts no new episode once the spend cap
is reached.

</details>

<details>
<summary><b>Determinism</b></summary>

- All data, rules and graders use a fixed clock, `SIM_NOW = 2026-11-30T12:00:00+05:30`,
  and a default seed of `42`. `tests/test_no_wall_clock.py` fails if simulation code reads
  the real clock.
- Two seed-42 builds give the same SHA-256 over a canonical dump of every table, and seed 43
  gives a different one. Rows read back from Postgres hash the same as the in-memory rows,
  and data generated under two different `PYTHONHASHSEED` values is identical.
- Saved runs are byte-identical when re-run, because the gzip timestamp is fixed and the
  seed decides everything else. LLM outputs are the one thing that isn't deterministic.

</details>

<details>
<summary><b>Repository layout</b></summary>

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
scripts/         # benchmarks, ablation, re-grading
tests/
reports/         # every result in this README comes from a file here
POLICY.md        # the handbook the agent works from
```

</details>
