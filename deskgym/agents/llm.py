"""One small interface over three LLM back ends.

    client = make_client()                       # from LLM_PROVIDER / LLM_MODEL / ...
    chat = client.start(system, tools, instruction)
    turn = chat.send()                           # text, tool calls, stop reason, usage
    chat.add_results([ToolResult(call.id, json_text, is_error)])

Providers format tools, tool calls and tool results differently, so each
adapter keeps its own message history and the agent loop never sees it.

  * anthropic          official SDK (Messages API, manual tool loop)
  * openai_compatible  raw HTTP to any /chat/completions server (local models, hosted APIs)
  * openai_responses   raw HTTP to OpenAI's /responses API (OpenAI, Azure OpenAI's v1
                       endpoint): the API that reasoning models take tools through
  * mock               scripted turns, for tests: no network, no cost
"""

import json
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from deskgym import config

# USD per million tokens: (input, output, cache read, cache write with the 5-minute TTL).
# Source: Anthropic's model table (cached 2026-11-03). Opus 5.5 and Sonnet 5.5 list their
# cache-read prices; cache writes are 1.25x input, and Haiku 5.5's cache read is the usual
# 0.1x input (Haiku 5.5's rates hold for prompts under 100K tokens; ours are far smaller).
#
# Azure OpenAI, Global deployment, pay-as-you-go: Azure's pricing page, read 2026-12-11.
# gpt-6.2-sol uses its short-context rates (a DeskGym prompt is a few thousand tokens).
# gpt-5-mini lists no cache-write price, so a write costs the same as ordinary input.
# The key is the Azure deployment name, so deploy each model under its own name.
#
# A model missing here is still run, but its cost is reported as None.
PRICES_PER_MTOK: dict[str, tuple[float, float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
    "gpt-6.2-sol": (2.00, 10.00, 0.10, 2.50),
    "gpt-5-mini": (0.25, 2.00, 0.03, 0.25),
}


class LLMError(Exception):
    """The provider failed (after the SDK's own retries). Not the agent's fault."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(f"{kind}: {message}")
        self.kind = kind


@dataclass
class Usage:
    input_tokens: int = 0  # uncached input
    output_tokens: int = 0  # includes thinking
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read_tokens + other.cache_read_tokens,
            self.cache_write_tokens + other.cache_write_tokens,
        )

    @property
    def total(self) -> int:
        """Every token the model read or wrote, cached or not (what the token budget counts)."""
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
        )

    def cost_usd(self, model: str) -> float | None:
        prices = PRICES_PER_MTOK.get(model)
        if prices is None:
            return None
        counts = (
            self.input_tokens,
            self.output_tokens,
            self.cache_read_tokens,
            self.cache_write_tokens,
        )
        return round(sum(n * p for n, p in zip(counts, prices, strict=True)) / 1e6, 6)


@dataclass
class ToolCall:
    id: str
    name: str
    args: Any  # usually a dict; whatever the model sent, so bad JSON reaches the tool layer


@dataclass
class ToolResult:
    call_id: str
    content: str
    is_error: bool = False


@dataclass
class Turn:
    text: str
    calls: list[ToolCall]
    stop: str  # tool_use | end_turn | max_tokens | refusal | other
    usage: Usage
    model: str  # the model that actually answered
    latency_s: float = 0.0


class Conversation(Protocol):
    def send(self) -> Turn: ...
    def add_results(self, results: list[ToolResult]) -> None: ...


class LLMClient(Protocol):
    model: str

    def start(self, system: str, tools: list[dict[str, Any]], user: str) -> Conversation: ...


# --- Anthropic ------------------------------------------------------------------------
class AnthropicLLM:
    """Messages API with a manual tool loop.

    No refusal fallback on purpose: in an eval, a silent switch to another model would
    mix two models' results. A refusal is recorded as the episode's outcome instead.
    """

    def __init__(
        self,
        model: str,
        api_key: str = "",
        effort: str = "",
        max_tokens: int = 16000,
        client: Any = None,
    ):
        import anthropic  # imported here so the mock and the tests never need it

        self._sdk = anthropic
        # No key given: the SDK falls back to ANTHROPIC_API_KEY or an `ant auth login` profile.
        # The SDK retries rate limits and 5xx itself; 4 parallel episodes may need a few more.
        self._client = client or anthropic.Anthropic(api_key=api_key or None, max_retries=5)
        self.model = model
        self.effort = "" if effort in ("", "none") else effort
        self.max_tokens = max_tokens

    def start(self, system: str, tools: list[dict[str, Any]], user: str) -> "_AnthropicChat":
        return _AnthropicChat(self, system, tools, user)


class _AnthropicChat:
    def __init__(self, llm: AnthropicLLM, system: str, tools: list[dict[str, Any]], user: str):
        self.llm = llm
        # Breakpoint 1: tools + system are the same in every episode, so all episodes share them.
        self.system = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        self.tools = [
            {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
            for t in tools
        ]
        self.messages: list[dict[str, Any]] = [{"role": "user", "content": user}]

    def send(self) -> Turn:
        sdk = self.llm._sdk
        extra: dict[str, Any] = {}
        if self.llm.effort:
            extra["output_config"] = {"effort": self.llm.effort}
        started = time.perf_counter()
        try:
            response = self.llm._client.messages.create(
                model=self.llm.model,
                max_tokens=self.llm.max_tokens,
                system=self.system,
                tools=self.tools,
                messages=self.messages,
                # Breakpoint 2 (automatic, on the last block): this episode's history so far,
                # so each turn reads the previous turn's prefix and writes only what is new.
                cache_control={"type": "ephemeral"},
                **extra,
            )
        except sdk.RateLimitError as e:
            raise LLMError("rate_limit", str(e)) from e
        except sdk.APIStatusError as e:
            raise LLMError(f"http_{e.status_code}", str(e)) from e
        except sdk.APIConnectionError as e:
            raise LLMError("connection", str(e)) from e
        latency = time.perf_counter() - started
        # Append the content unchanged: thinking blocks must go back exactly as received.
        self.messages.append({"role": "assistant", "content": response.content})
        calls = [ToolCall(b.id, b.name, b.input) for b in response.content if b.type == "tool_use"]
        stop = response.stop_reason
        if stop not in ("tool_use", "end_turn", "max_tokens", "refusal"):
            stop = "other"
        u = response.usage
        usage = Usage(
            u.input_tokens,
            u.output_tokens,
            u.cache_read_input_tokens or 0,
            u.cache_creation_input_tokens or 0,
        )
        text = "".join(b.text for b in response.content if b.type == "text")
        return Turn(text, calls, stop, usage, response.model, latency)

    def add_results(self, results: list[ToolResult]) -> None:
        # Every result of a turn goes back in one user message.
        blocks = [
            {"type": "tool_result", "tool_use_id": r.call_id, "content": r.content}
            | ({"is_error": True} if r.is_error else {})
            for r in results
        ]
        self.messages.append({"role": "user", "content": blocks})


# --- OpenAI-compatible chat completions ----------------------------------------------
class OpenAICompatibleLLM:
    """Any server speaking the /chat/completions protocol (vLLM, Ollama, hosted APIs)."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str = "",
        max_tokens: int = 16000,
        http: httpx.Client | None = None,
        max_retries: int = 5,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if not base_url and http is None:
            raise ValueError("openai_compatible needs LLM_BASE_URL, e.g. http://localhost:11434/v1")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = http or httpx.Client(base_url=base_url, headers=headers, timeout=300)
        self.model = model
        self.max_tokens = max_tokens
        self.max_retries = max_retries  # the Anthropic SDK does its own; here we do it
        self._sleep = sleep  # injectable, so tests don't wait

    def start(self, system: str, tools: list[dict[str, Any]], user: str) -> "_OpenAIChat":
        return _OpenAIChat(self, system, tools, user)

    def post(self, body: dict[str, Any], path: str = "/chat/completions") -> httpx.Response:
        """POST with retries on rate limits (429), server errors (5xx) and dropped connections.

        Any other error (a bad request, a wrong key) is ours to fix, so it fails at once.
        """
        for attempt in range(self.max_retries + 1):
            response = None
            try:
                response = self._http.post(path, json=body)
            except httpx.HTTPError as e:
                error = LLMError("connection", str(e))
            else:
                if response.is_success:
                    return response
                error = LLMError(f"http_{response.status_code}", response.text[:500])
                if response.status_code != 429 and response.status_code < 500:
                    raise error
            if attempt < self.max_retries:
                self._sleep(retry_delay(response, attempt))
        raise error


def retry_delay(response: httpx.Response | None, attempt: int) -> float:
    """Seconds to wait: the server's own hint when it sends one, else 1, 2, 4, ... (max 60)."""
    if response is not None:
        # Azure sends retry-after-ms; the standard header is in whole seconds (or a date,
        # which float() rejects, so we fall back to backing off).
        for header, seconds in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
            try:
                return min(float(response.headers[header]) * seconds, 60.0)
            except (KeyError, ValueError):
                continue
    return min(2.0**attempt, 60.0)


class _OpenAIChat:
    def __init__(self, llm: OpenAICompatibleLLM, system: str, tools: list[dict], user: str):
        self.llm = llm
        self.tools = [{"type": "function", "function": t} for t in tools]
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def send(self) -> Turn:
        body = {
            "model": self.llm.model,
            "messages": self.messages,
            "tools": self.tools,
            # OpenAI's current name for the output cap: reasoning models (gpt-5 and later,
            # on OpenAI and on Azure) reject the older max_tokens.
            "max_completion_tokens": self.llm.max_tokens,
        }
        started = time.perf_counter()
        response = self.llm.post(body)  # latency includes retry waits, as with the SDK
        latency = time.perf_counter() - started
        data = response.json()
        choice = data["choices"][0]
        message = choice["message"]
        self.messages.append(
            {k: message[k] for k in ("role", "content", "tool_calls") if message.get(k)}
        )
        calls = []
        for call in message.get("tool_calls") or []:
            raw = call["function"].get("arguments") or "{}"
            try:
                args = json.loads(raw)
            except json.JSONDecodeError:
                args = raw  # the tool layer answers invalid_args, and the step counts
            calls.append(ToolCall(call["id"], call["function"]["name"], args))
        finish = choice.get("finish_reason")
        stop = {"tool_calls": "tool_use", "stop": "end_turn", "length": "max_tokens"}.get(
            finish, "other"
        )
        # prompt_tokens includes the cached part; completion_tokens includes reasoning.
        u = data.get("usage") or {}
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        usage = Usage(u.get("prompt_tokens", 0) - cached, u.get("completion_tokens", 0), cached)
        return Turn(
            message.get("content") or "", calls, stop, usage, data.get("model", ""), latency
        )

    def add_results(self, results: list[ToolResult]) -> None:
        for r in results:
            self.messages.append({"role": "tool", "tool_call_id": r.call_id, "content": r.content})


# --- OpenAI Responses API -------------------------------------------------------------
class OpenAIResponsesLLM(OpenAICompatibleLLM):
    """OpenAI's /responses API. Same auth and retries as chat completions, other formats.

    Azure takes function tools on gpt-6.2-sol together with reasoning only through this
    API; on /chat/completions the model would have to run with reasoning off.
    """

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str = "",
        effort: str = "medium",
        max_tokens: int = 16000,
        http: httpx.Client | None = None,
        max_retries: int = 5,
        sleep: Callable[[float], None] = time.sleep,
    ):
        super().__init__(model, base_url, api_key, max_tokens, http, max_retries, sleep)
        self.effort = effort

    def start(self, system: str, tools: list[dict[str, Any]], user: str) -> "_ResponsesChat":
        return _ResponsesChat(self, system, tools, user)


class _ResponsesChat:
    """Stateless: each request carries the whole history (store=False), so nothing is kept
    on the server. Reasoning items come back encrypted and go back unchanged, so the model
    keeps its reasoning across tool calls, as the Anthropic adapter does with thinking.
    """

    def __init__(self, llm: OpenAIResponsesLLM, system: str, tools: list[dict], user: str):
        self.llm = llm
        self.system = system
        # strict=False: the API's default is strict, which would reject our schemas.
        # Without it the model can send bad args, which the tool layer reports.
        self.tools = [{"type": "function", **t, "strict": False} for t in tools]
        self.input: list[dict[str, Any]] = [{"role": "user", "content": user}]

    def send(self) -> Turn:
        body: dict[str, Any] = {
            "model": self.llm.model,
            "instructions": self.system,
            "input": self.input,
            "tools": self.tools,
            "max_output_tokens": self.llm.max_tokens,
            "store": False,
            "include": ["reasoning.encrypted_content"],
        }
        if self.llm.effort != "none":
            body["reasoning"] = {"effort": self.llm.effort}
        started = time.perf_counter()
        response = self.llm.post(body, "/responses")
        latency = time.perf_counter() - started
        data = response.json()
        output = data.get("output") or []
        self.input.extend(output)  # reasoning, messages and calls all go back next time

        calls, texts, refused = [], [], False
        for item in output:
            if item.get("type") == "function_call":
                raw = item.get("arguments") or "{}"
                try:
                    args = json.loads(raw)
                except json.JSONDecodeError:
                    args = raw  # the tool layer answers invalid_args, and the step counts
                calls.append(ToolCall(item["call_id"], item["name"], args))
            elif item.get("type") == "message":
                for part in item.get("content") or []:
                    if part.get("type") == "output_text":
                        texts.append(part.get("text", ""))
                    elif part.get("type") == "refusal":
                        refused = True

        status = data.get("status")
        if status == "incomplete":
            reason = (data.get("incomplete_details") or {}).get("reason")
            stop = {"max_output_tokens": "max_tokens", "content_filter": "refusal"}.get(
                reason, "other"
            )
        elif status != "completed":
            stop = "other"
        elif refused:
            stop = "refusal"
        else:
            stop = "tool_use" if calls else "end_turn"

        # input_tokens includes the cached part; output_tokens includes reasoning.
        u = data.get("usage") or {}
        cached = (u.get("input_tokens_details") or {}).get("cached_tokens") or 0
        usage = Usage(u.get("input_tokens", 0) - cached, u.get("output_tokens", 0), cached)
        return Turn("\n".join(texts), calls, stop, usage, data.get("model", ""), latency)

    def add_results(self, results: list[ToolResult]) -> None:
        # No error flag in this format: the content itself says {"error": ...}.
        self.input.extend(
            {"type": "function_call_output", "call_id": r.call_id, "output": r.content}
            for r in results
        )


# --- Mock -----------------------------------------------------------------------------
@dataclass
class MockLLM:
    """Plays back scripted turns, for tests and offline estimates. No network, no cost.

    Each turn is a list of (tool, args) calls, a final text reply, or a ready-made Turn
    (to fake max_tokens, refusals, odd usage). Usage is counted from characters and
    split like a cached loop: each turn reads the previous turn's prefix and writes the
    rest. Output counts only the visible calls: a mock has no thinking.
    """

    turns: list[Any]
    model: str = "mock"
    chars_per_token: float = 4.0
    instructions: list[str] = field(default_factory=list)  # what each episode was told
    results: list[ToolResult] = field(default_factory=list)  # everything fed back

    @classmethod
    def from_steps(cls, steps: Iterable[tuple[str, Any]], final: str = "Done.", **kw: Any):
        return cls([[step] for step in steps] + [final], **kw)

    def start(self, system: str, tools: list[dict[str, Any]], user: str) -> "_MockChat":
        self.instructions.append(user)
        return _MockChat(self, len(system) + len(json.dumps(tools)) + len(user))


@dataclass
class _MockChat:
    llm: MockLLM
    context_chars: int  # what the next request would send
    cached_chars: int = 0  # the prefix the previous request cached
    index: int = 0

    def _tokens(self, chars: int) -> int:
        return round(chars / self.llm.chars_per_token)

    def send(self) -> Turn:
        turns = self.llm.turns
        turn = turns[self.index] if self.index < len(turns) else "Nothing left to do."
        self.index += 1
        if isinstance(turn, Turn):
            return turn
        sent = json.dumps(turn, default=str)
        usage = Usage(
            output_tokens=self._tokens(len(sent)),
            cache_read_tokens=self._tokens(self.cached_chars),
            cache_write_tokens=self._tokens(self.context_chars - self.cached_chars),
        )
        self.cached_chars = self.context_chars
        if isinstance(turn, str):
            return Turn(turn, [], "end_turn", usage, self.llm.model)
        calls = [ToolCall(f"call_{self.index}_{i}", t, a) for i, (t, a) in enumerate(turn)]
        self.context_chars += len(sent)
        return Turn("", calls, "tool_use", usage, self.llm.model)

    def add_results(self, results: list[ToolResult]) -> None:
        self.llm.results.extend(results)
        self.context_chars += sum(len(r.content) for r in results)


def make_client(
    provider: str = config.LLM_PROVIDER,
    model: str = config.LLM_MODEL,
    base_url: str = config.LLM_BASE_URL,
    api_key: str = config.LLM_API_KEY,
    effort: str = config.LLM_EFFORT,
    max_tokens: int = config.LLM_MAX_TOKENS,
) -> LLMClient:
    if provider == "anthropic":
        return AnthropicLLM(model, api_key, effort, max_tokens)
    if provider == "openai_compatible":
        return OpenAICompatibleLLM(model, base_url, api_key, max_tokens)
    if provider == "openai_responses":
        return OpenAIResponsesLLM(model, base_url, api_key, effort, max_tokens)
    raise ValueError(f"unknown LLM_PROVIDER {provider!r} (mock clients are built in code)")
