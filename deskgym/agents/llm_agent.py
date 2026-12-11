"""The LLM agent: the handbook as system prompt, the 13 tools, one manual tool loop.

The loop stops when the agent calls `finish`, the environment's 25-step limit
ends the episode, the token budget runs out, or the model stops calling tools
(or is cut off, refuses, or the API fails). Whatever happened, the runner then
grades the database the episode left behind.

Token accounting is per LLM call. A call's tokens are logged on the first step it
produced; the tokens of a final call that produced no step go in `final_usage`,
and the runner logs them on the closing `finish` step. So the steps' tokens
always add up to the episode total.
"""

import json
import random
from collections import Counter
from typing import Any

from deskgym import config
from deskgym.agents.llm import LLMClient, LLMError, ToolResult, Turn, Usage
from deskgym.env.tools import tool_schemas
from deskgym.eval.runner import Agent, StepFn

HANDBOOK = (config.REPO_ROOT / "POLICY.md").read_text()

# Fixed text (no clock reads), so the prompt is byte-identical in every episode and caches.
SYSTEM_PROMPT = f"""{HANDBOOK}
## How to work

- The current time is {config.SIM_NOW:%d %b %Y, %H:%M} IST.
- You act only through the tools. Look facts up before you act on them.
- Every tool call counts toward a limit of {config.MAX_STEPS}, failed calls included.
- When every ticket in your instructions is handled, call `finish` with a one-line summary.
"""


def _blank() -> dict[str, Any]:
    return {"llm_calls": 0, **vars(Usage()), "latency_s": 0.0}


def _add(pending: dict[str, Any], turn: Turn) -> dict[str, Any]:
    out = {k: pending[k] + v for k, v in vars(turn.usage).items()}
    out["llm_calls"] = pending["llm_calls"] + 1
    out["latency_s"] = round(pending["latency_s"] + turn.latency_s, 3)
    return out


def llm_agent(client: LLMClient, token_budget: int = config.LLM_TOKEN_BUDGET) -> Agent:
    def agent(instruction: str, step: StepFn, rng: random.Random) -> dict[str, Any]:
        chat = client.start(SYSTEM_PROMPT, tool_schemas(), instruction)
        total = Usage()
        pending = _blank()  # tokens of calls not yet logged on a step
        step_usage: list[dict[str, Any]] = []
        stop_reasons: Counter[str] = Counter()
        served_by: Counter[str] = Counter()
        texts: list[str] = []
        stopped_by, llm_error, llm_error_message = "", None, None

        # Each turn that goes on makes at least one step, so the step limit ends the loop
        # first; the bound only guards against a bug turning this into an endless loop.
        for _ in range(config.MAX_STEPS + 1):
            try:
                turn = chat.send()
            except LLMError as e:
                # Keep the provider's message: the kind alone ("http_400") says what
                # failed but not why.
                stopped_by, llm_error, llm_error_message = "llm_error", e.kind, str(e)
                break
            total += turn.usage
            pending = _add(pending, turn)
            stop_reasons[turn.stop] += 1
            served_by[turn.model] += 1
            if turn.text:
                texts.append(turn.text)
            # A turn cut off by max_tokens, or a refusal, may hold a half-written call: skip it.
            if turn.stop in ("max_tokens", "refusal"):
                stopped_by = turn.stop
                break
            if not turn.calls:
                stopped_by = "no_tool_call"
                break

            results = []
            for call in turn.calls:
                out = step(call.name, call.args)
                step_usage.append(pending)
                pending = _blank()
                observation = out["observation"]
                text = json.dumps(observation, ensure_ascii=False, default=str)
                results.append(ToolResult(call.id, text, "error" in observation))
                if out["done"]:
                    finished = call.name == "finish" and "error" not in observation
                    stopped_by = "finish" if finished else "step_limit"
                    break
            if stopped_by:
                break
            if total.total >= token_budget:
                stopped_by = "token_budget"
                break
            chat.add_results(results)
        else:
            stopped_by = "loop_guard"

        latency = sum(u["latency_s"] for u in step_usage) + pending["latency_s"]
        return {
            "summary": texts[-1] if texts else "",
            "meta": {
                "model": client.model,
                "served_by": dict(served_by),
                "stopped_by": stopped_by,
                "llm_error": llm_error,
                "llm_error_message": llm_error_message,
                "llm_calls": sum(stop_reasons.values()),
                "stop_reasons": dict(stop_reasons),
                "usage": vars(total),
                "cost_usd": total.cost_usd(client.model),
                "llm_latency_s": round(latency, 3),
                "token_budget": token_budget,
                "step_usage": step_usage,
                "final_usage": pending,
                "final_text": texts[-1][:2000] if texts else "",
            },
        }

    return agent
