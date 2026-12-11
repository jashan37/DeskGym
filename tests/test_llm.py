"""The LLM adapters, without a network: fake SDK client, fake HTTP transport."""

import json
from types import SimpleNamespace

import httpx
import pytest

from deskgym.agents.llm import (
    AnthropicLLM,
    LLMError,
    MockLLM,
    OpenAICompatibleLLM,
    OpenAIResponsesLLM,
    ToolResult,
    Usage,
    make_client,
)


def test_cost_uses_the_price_table() -> None:
    million = Usage(1_000_000, 1_000_000, 1_000_000, 1_000_000)
    # Opus 5.5: $4 in, $20 out, $0.20 cache read, $5 cache write (1.25x input)
    assert million.cost_usd("claude-opus-5-5") == pytest.approx(29.2)
    assert million.total == 4_000_000
    assert Usage(output_tokens=10).cost_usd("some-local-model") is None
    # Azure gpt-6.2-sol: $2 in, $10 out, $0.10 cached input, $2.50 cache write
    assert million.cost_usd("gpt-6.2-sol") == pytest.approx(14.6)


def test_unknown_provider_and_missing_base_url_fail_early() -> None:
    with pytest.raises(ValueError):
        make_client("nope", "m")
    with pytest.raises(ValueError):
        make_client("openai_compatible", "m", base_url="")
    with pytest.raises(ValueError):
        make_client("openai_responses", "m", base_url="")


# --- Anthropic ----------------------------------------------------------------------------
class FakeMessages:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def create(self, **kwargs):
        # Copy messages: the adapter keeps appending to the same list afterwards.
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.responses.pop(0)


def _block(**kw):
    return SimpleNamespace(**kw)


def _response(content, stop, model="claude-opus-5-5"):
    usage = SimpleNamespace(
        input_tokens=10, output_tokens=5, cache_read_input_tokens=100, cache_creation_input_tokens=7
    )
    return SimpleNamespace(content=content, stop_reason=stop, usage=usage, model=model)


TOOLS = [
    {"name": "get_order", "description": "Look up an order.", "parameters": {"type": "object"}}
]


def test_anthropic_request_shape_and_tool_round_trip() -> None:
    thinking = _block(type="thinking", thinking="", signature="sig")
    call = _block(type="tool_use", id="tu_1", name="get_order", input={"order_id": 7})
    fake = FakeMessages(
        [
            _response([thinking, call], "tool_use"),
            _response([_block(type="text", text="All done.")], "end_turn"),
        ]
    )
    llm = AnthropicLLM("claude-opus-5-5", effort="medium", client=SimpleNamespace(messages=fake))
    chat = llm.start("SYSTEM", TOOLS, "Handle ticket 1")

    turn = chat.send()
    assert turn.stop == "tool_use" and turn.calls[0].args == {"order_id": 7}
    assert turn.usage == Usage(10, 5, 100, 7)
    first = fake.requests[0]
    assert first["system"][0]["cache_control"] == {"type": "ephemeral"}  # shared prefix
    assert first["cache_control"] == {"type": "ephemeral"}  # rolling history
    assert first["output_config"] == {"effort": "medium"}
    assert first["tools"][0]["input_schema"] == {"type": "object"}

    chat.add_results([ToolResult("tu_1", '{"error": "x"}', is_error=True)])
    assert chat.send().text == "All done."
    history = fake.requests[1]["messages"]
    # The assistant turn goes back unchanged (thinking block included) ...
    assert history[1] == {"role": "assistant", "content": [thinking, call]}
    # ... and the results go back in one user message.
    assert history[2] == {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "tu_1",
                "content": '{"error": "x"}',
                "is_error": True,
            }
        ],
    }


def test_anthropic_effort_none_sends_no_output_config() -> None:
    fake = FakeMessages([_response([_block(type="text", text="hi")], "end_turn")])
    AnthropicLLM("m", effort="none", client=SimpleNamespace(messages=fake)).start(
        "S", TOOLS, "U"
    ).send()
    assert "output_config" not in fake.requests[0]


def test_anthropic_maps_unexpected_stop_reasons_to_other() -> None:
    fake = FakeMessages([_response([], "pause_turn")])
    turn = AnthropicLLM("m", client=SimpleNamespace(messages=fake)).start("S", TOOLS, "U").send()
    assert turn.stop == "other"


# --- OpenAI-compatible --------------------------------------------------------------------
def test_openai_compatible_round_trip() -> None:
    bodies = []
    replies = [
        {
            "model": "local-7b",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "get_order", "arguments": '{"order_id": 7}'},
                            },
                            {
                                "id": "c2",
                                "type": "function",
                                "function": {"name": "get_order", "arguments": "{bad json"},
                            },
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 50,
                "completion_tokens": 9,
                "prompt_tokens_details": {"cached_tokens": 30},
            },
        },
        {
            "model": "local-7b",
            "choices": [
                {"finish_reason": "stop", "message": {"role": "assistant", "content": "Done."}}
            ],
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=replies[len(bodies) - 1])

    http = httpx.Client(base_url="http://llm.test/v1", transport=httpx.MockTransport(handler))
    chat = OpenAICompatibleLLM("local-7b", "", http=http).start("SYSTEM", TOOLS, "U")
    turn = chat.send()
    assert turn.stop == "tool_use"
    assert turn.usage == Usage(20, 9, cache_read_tokens=30)  # 50 prompt tokens, 30 cached
    assert turn.calls[0].args == {"order_id": 7}
    assert turn.calls[1].args == "{bad json"  # passed on, so the tool layer reports it
    assert bodies[0]["tools"][0] == {"type": "function", "function": TOOLS[0]}
    assert bodies[0]["max_completion_tokens"] == 16000 and "max_tokens" not in bodies[0]

    chat.add_results([ToolResult("c1", "{}"), ToolResult("c2", '{"error": "invalid_args"}', True)])
    assert chat.send().stop == "end_turn"
    sent = bodies[1]["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "tool", "tool"]
    assert sent[4] == {"role": "tool", "tool_call_id": "c2", "content": '{"error": "invalid_args"}'}


def _replying(*responses: httpx.Response) -> tuple[httpx.Client, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return responses[min(len(seen), len(responses)) - 1]  # the last one repeats

    return httpx.Client(base_url="http://llm.test/v1", transport=httpx.MockTransport(handler)), seen


DONE = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]}


def test_openai_compatible_waits_as_told_on_a_rate_limit() -> None:
    http, seen = _replying(
        httpx.Response(429, headers={"retry-after-ms": "1500"}),
        httpx.Response(429, headers={"retry-after": "3"}),
        httpx.Response(200, json=DONE),
    )
    waits: list[float] = []
    llm = OpenAICompatibleLLM("m", "", http=http, sleep=waits.append)
    assert llm.start("S", TOOLS, "U").send().text == "ok"
    assert waits == [1.5, 3.0] and len(seen) == 3


def test_openai_compatible_gives_up_on_server_errors_after_backing_off() -> None:
    http, seen = _replying(httpx.Response(503, text="overloaded"))
    waits: list[float] = []
    llm = OpenAICompatibleLLM("m", "", http=http, max_retries=3, sleep=waits.append)
    with pytest.raises(LLMError) as exc:
        llm.start("S", TOOLS, "U").send()
    assert exc.value.kind == "http_503"
    assert waits == [1.0, 2.0, 4.0] and len(seen) == 4  # first try + 3 retries


def test_openai_compatible_does_not_retry_a_bad_request() -> None:
    http, seen = _replying(httpx.Response(400, text="Unsupported parameter"))
    waits: list[float] = []
    with pytest.raises(LLMError) as exc:
        OpenAICompatibleLLM("m", "", http=http, sleep=waits.append).start("S", TOOLS, "U").send()
    assert exc.value.kind == "http_400" and "Unsupported" in str(exc.value)
    assert waits == [] and len(seen) == 1


# --- OpenAI Responses API ---------------------------------------------------------------
REASONING = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "opaque"}


def _call(call_id: str, arguments: str) -> dict:
    return {
        "type": "function_call",
        "call_id": call_id,
        "name": "get_order",
        "arguments": arguments,
    }


def test_responses_round_trip_replays_reasoning_and_calls() -> None:
    first = {
        "model": "gpt-6.2-sol",
        "status": "completed",
        "output": [REASONING, _call("c1", '{"order_id": 7}'), _call("c2", "{bad json")],
        "usage": {
            "input_tokens": 50,
            "output_tokens": 9,
            "input_tokens_details": {"cached_tokens": 30},
        },
    }
    second = {
        "model": "gpt-6.2-sol",
        "status": "completed",
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "Done."}]},
        ],
    }
    http, seen = _replying(httpx.Response(200, json=first), httpx.Response(200, json=second))
    chat = OpenAIResponsesLLM("gpt-6.2-sol", "", effort="medium", http=http).start(
        "SYSTEM", TOOLS, "U"
    )

    turn = chat.send()
    assert turn.stop == "tool_use"
    assert turn.usage == Usage(20, 9, cache_read_tokens=30)  # 50 input tokens, 30 cached
    assert turn.calls[0].args == {"order_id": 7}
    assert turn.calls[1].args == "{bad json"  # passed on, so the tool layer reports it
    body = json.loads(seen[0].content)
    assert seen[0].url.path == "/v1/responses"
    assert body["instructions"] == "SYSTEM" and body["input"] == [{"role": "user", "content": "U"}]
    assert body["tools"][0] == {"type": "function", **TOOLS[0], "strict": False}
    assert body["reasoning"] == {"effort": "medium"} and body["max_output_tokens"] == 16000
    assert body["store"] is False and body["include"] == ["reasoning.encrypted_content"]

    chat.add_results([ToolResult("c1", "{}"), ToolResult("c2", '{"error": "invalid_args"}', True)])
    turn = chat.send()
    assert turn.stop == "end_turn" and turn.text == "Done."
    history = json.loads(seen[1].content)["input"]
    assert history[1] == REASONING  # back unchanged, encrypted reasoning included
    assert [i.get("type") for i in history[1:]] == [
        "reasoning",
        "function_call",
        "function_call",
        "function_call_output",
        "function_call_output",
    ]
    assert history[5] == {
        "type": "function_call_output",
        "call_id": "c2",
        "output": '{"error": "invalid_args"}',
    }


@pytest.mark.parametrize(
    ("reply", "stop"),
    [
        (
            {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}},
            "max_tokens",
        ),
        ({"status": "incomplete", "incomplete_details": {"reason": "content_filter"}}, "refusal"),
        (
            {
                "status": "completed",
                "output": [{"type": "message", "content": [{"type": "refusal", "refusal": "no"}]}],
            },
            "refusal",
        ),
        ({"status": "failed"}, "other"),
    ],
)
def test_responses_stop_reasons(reply: dict, stop: str) -> None:
    http, _ = _replying(httpx.Response(200, json={"output": [], **reply}))
    assert OpenAIResponsesLLM("m", "", http=http).start("S", TOOLS, "U").send().stop == stop


def test_responses_effort_none_sends_no_reasoning_setting() -> None:
    http, seen = _replying(httpx.Response(200, json={"status": "completed", "output": []}))
    OpenAIResponsesLLM("m", "", effort="none", http=http).start("S", TOOLS, "U").send()
    assert "reasoning" not in json.loads(seen[0].content)


# --- Mock ---------------------------------------------------------------------------------
def test_mock_usage_looks_like_a_cached_loop() -> None:
    mock = MockLLM.from_steps([("get_order", {"order_id": 1})], chars_per_token=1)
    chat = mock.start("S" * 100, [], "U" * 10)  # 100 + len("[]") + 10 = 112 chars
    first = chat.send().usage
    assert first.cache_read_tokens == 0 and first.cache_write_tokens == 112
    chat.add_results([ToolResult("call_1_0", "R" * 50)])
    second = chat.send().usage
    assert second.cache_read_tokens == 112  # reads what the first turn wrote
    assert second.cache_write_tokens == first.output_tokens + 50  # its call + the result
    assert mock.instructions == ["U" * 10]
