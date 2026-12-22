"""Tests for VertexAIProvider, with the google-genai client mocked."""

from __future__ import annotations

import base64
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

pytest.importorskip("google.genai")
from google.genai import errors, types

from anycore import (
    AuthenticationError,
    ConfigurationError,
    InvalidRequestError,
    Message,
    ModelNotFoundError,
    ModelProvider,
    ProviderUnavailableError,
    RateLimitError,
    Tool,
    ToolCall,
)
from anycore.providers.vertex_ai import VertexAIProvider

MODEL = "gemini-test"

WEATHER = Tool(
    name="get_weather",
    description="Get the weather.",
    parameters={"type": "object", "properties": {"city": {"type": "string"}}},
)


def response(
    parts: list[types.Part],
    finish_reason: str | None = "STOP",
    usage: tuple[int, int, int] | None = (10, 4, 0),
) -> types.GenerateContentResponse:
    metadata = None
    if usage is not None:
        metadata = types.GenerateContentResponseUsageMetadata(
            prompt_token_count=usage[0],
            candidates_token_count=usage[1],
            thoughts_token_count=usage[2],
        )
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=parts),
                finish_reason=finish_reason,
            )
        ],
        usage_metadata=metadata,
    )


async def as_stream(
    chunks: list[types.GenerateContentResponse],
) -> AsyncIterator[types.GenerateContentResponse]:
    for item in chunks:
        yield item


def make_provider(**kwargs: Any) -> tuple[VertexAIProvider, MagicMock]:
    client = MagicMock()
    client.aio.models.generate_content = AsyncMock(
        return_value=response([types.Part(text="Hello!")])
    )
    return VertexAIProvider(model=MODEL, client=client, **kwargs), client


def api_error(status: int) -> errors.APIError:
    payload = {"error": {"code": status, "message": "provider said no", "status": "FAILED"}}
    error_type = errors.ClientError if status < 500 else errors.ServerError
    return error_type(status, payload)


def test_implements_the_protocol() -> None:
    assert isinstance(make_provider()[0], ModelProvider)


def test_model_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VERTEX_MODEL", raising=False)
    with pytest.raises(ConfigurationError, match="VERTEX_MODEL"):
        VertexAIProvider(client=MagicMock())


def test_api_key_selects_the_gemini_developer_api() -> None:
    provider = VertexAIProvider(model=MODEL, api_key="test-key")
    assert provider.client.vertexai is False


async def test_chat_parses_text_usage_and_stop_reason() -> None:
    provider, client = make_provider()
    client.aio.models.generate_content.return_value = response(
        [
            types.Part(text="internal reasoning", thought=True),
            types.Part(text="Hello!"),
        ],
        usage=(10, 4, 6),
    )
    reply = await provider.chat("Hi")

    assert reply.text == "Hello!"  # thought parts are not part of the answer
    assert reply.stop_reason == "end_turn"
    assert (reply.usage.input_tokens, reply.usage.output_tokens) == (10, 10)
    assert reply.model == MODEL


async def test_request_carries_system_options_tools_and_extras() -> None:
    provider, client = make_provider(max_tokens=256, temperature=0.1)
    await provider.chat(
        [Message.system("From messages."), Message.user("Hi")],
        system="From argument.",
        tools=[WEATHER],
        temperature=0.7,
        top_p=0.9,
        stop=["END"],
        seed=7,
    )

    call = client.aio.models.generate_content.call_args.kwargs
    assert call["model"] == MODEL
    assert [(c.role, c.parts[0].text) for c in call["contents"]] == [("user", "Hi")]

    config = call["config"]
    assert config.system_instruction == "From argument.\n\nFrom messages."
    assert config.max_output_tokens == 256  # constructor default
    assert config.temperature == 0.7  # per-call override wins
    assert config.top_p == 0.9
    assert config.stop_sequences == ["END"]
    assert config.seed == 7
    declaration = config.tools[0].function_declarations[0]
    assert (declaration.name, declaration.description) == ("get_weather", "Get the weather.")
    assert declaration.parameters_json_schema == WEATHER.parameters
    assert config.automatic_function_calling.disable is True


async def test_invalid_extra_option_is_an_invalid_request() -> None:
    provider, _ = make_provider()
    with pytest.raises(InvalidRequestError, match="Invalid generation options"):
        await provider.chat("Hi", not_a_real_option=True)


async def test_tool_conversation_is_converted() -> None:
    provider, client = make_provider()
    signature = base64.b64encode(b"opaque-signature").decode()
    await provider.chat(
        [
            Message.user("Weather in Seoul and Busan?"),
            Message.assistant(
                "Checking.",
                [
                    ToolCall(
                        "c1", "get_weather", {"city": "Seoul"}, {"thought_signature": signature}
                    ),
                    ToolCall("c2", "get_weather", {"city": "Busan"}),
                ],
            ),
            Message.tool("Sunny", tool_call_id="c1"),  # name is resolved from the call id
            Message.tool("Rainy", tool_call_id="c2", name="get_weather"),
        ]
    )

    contents = client.aio.models.generate_content.call_args.kwargs["contents"]
    assert [c.role for c in contents] == ["user", "model", "user"]

    model_parts = contents[1].parts
    assert model_parts[0].text == "Checking."
    assert model_parts[1].function_call.name == "get_weather"
    assert model_parts[1].function_call.args == {"city": "Seoul"}
    assert model_parts[1].thought_signature == b"opaque-signature"
    assert model_parts[2].thought_signature is None

    # Both function responses are merged into one user turn.
    results = [part.function_response for part in contents[2].parts]
    assert [(r.name, r.response) for r in results] == [
        ("get_weather", {"result": "Sunny"}),
        ("get_weather", {"result": "Rainy"}),
    ]


async def test_chat_parses_tool_calls_and_thought_signatures() -> None:
    provider, client = make_provider()
    client.aio.models.generate_content.return_value = response(
        [
            types.Part(
                function_call=types.FunctionCall(name="get_weather", args={"city": "Seoul"}),
                thought_signature=b"opaque-signature",
            )
        ]
    )
    reply = await provider.chat("Weather?", tools=[WEATHER])

    # Gemini reports STOP even when it calls tools; anycore normalizes it.
    assert reply.stop_reason == "tool_use"
    (call,) = reply.tool_calls
    assert (call.name, call.arguments) == ("get_weather", {"city": "Seoul"})
    assert call.id.startswith("call_")  # generated, since Gemini returned no id
    assert base64.b64decode(call.extra["thought_signature"]) == b"opaque-signature"


@pytest.mark.parametrize(
    ("finish_reason", "expected"),
    [("MAX_TOKENS", "max_tokens"), ("SAFETY", "content_filter"), ("LANGUAGE", "other")],
)
async def test_finish_reasons_are_normalized(finish_reason: str, expected: str) -> None:
    provider, client = make_provider()
    client.aio.models.generate_content.return_value = response(
        [types.Part(text="...")], finish_reason=finish_reason
    )
    assert (await provider.chat("Hi")).stop_reason == expected


async def test_blocked_prompt_is_reported_as_content_filter() -> None:
    provider, client = make_provider()
    client.aio.models.generate_content.return_value = types.GenerateContentResponse(
        candidates=[],
        prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason="SAFETY"),
    )
    reply = await provider.chat("Hi")
    assert (reply.text, reply.stop_reason) == ("", "content_filter")


async def test_stream_yields_text_tool_calls_and_a_final_response() -> None:
    provider, client = make_provider()
    client.aio.models.generate_content_stream = AsyncMock(
        return_value=as_stream(
            [
                response([types.Part(text="Let me ")], finish_reason=None, usage=None),
                response([types.Part(text="check.")], finish_reason=None, usage=None),
                response(
                    [
                        types.Part(
                            function_call=types.FunctionCall(
                                id="fc_1", name="get_weather", args={"city": "Seoul"}
                            )
                        )
                    ],
                    finish_reason="STOP",
                    usage=(20, 9, 0),
                ),
            ]
        )
    )

    events = [event async for event in provider.stream("Weather?", tools=[WEATHER])]

    assert [event.type for event in events] == ["text", "text", "tool_call", "done"]
    assert events[2].tool_call == ToolCall("fc_1", "get_weather", {"city": "Seoul"})
    final = events[-1].response
    assert final is not None
    assert final.text == "Let me check."
    assert final.stop_reason == "tool_use"
    assert final.usage.total_tokens == 29


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (400, InvalidRequestError),
        (401, AuthenticationError),
        (403, AuthenticationError),
        (404, ModelNotFoundError),
        (429, RateLimitError),
        (503, ProviderUnavailableError),
    ],
)
async def test_api_errors_are_translated(status: int, expected: type[Exception]) -> None:
    provider, client = make_provider()
    client.aio.models.generate_content.side_effect = api_error(status)

    with pytest.raises(expected) as raised:
        await provider.chat("Hi")

    error = raised.value
    assert error.provider == "vertex_ai"  # type: ignore[attr-defined]
    assert error.status_code == status  # type: ignore[attr-defined]
    assert isinstance(error.__cause__, errors.APIError)


async def test_errors_while_streaming_are_translated() -> None:
    provider, client = make_provider()

    async def failing_stream() -> AsyncIterator[types.GenerateContentResponse]:
        yield response([types.Part(text="partial")], finish_reason=None, usage=None)
        raise api_error(429)

    client.aio.models.generate_content_stream = AsyncMock(return_value=failing_stream())

    received = []
    with pytest.raises(RateLimitError):
        async for event in provider.stream("Hi"):
            received.append(event)
    assert [event.text for event in received] == ["partial"]


async def test_blocked_prompt_while_streaming_is_reported_as_content_filter() -> None:
    provider, client = make_provider()
    blocked = types.GenerateContentResponse(
        candidates=[],
        prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason="SAFETY"),
    )
    client.aio.models.generate_content_stream = AsyncMock(return_value=as_stream([blocked]))

    events = [event async for event in provider.stream("Hi")]
    assert [event.type for event in events] == ["done"]
    assert events[0].response is not None
    assert events[0].response.stop_reason == "content_filter"


async def test_upstream_stream_is_closed_when_the_consumer_stops_early() -> None:
    provider, client = make_provider()
    upstream = as_stream(
        [response([types.Part(text="one")], None), response([types.Part(text="two")])]
    )
    client.aio.models.generate_content_stream = AsyncMock(return_value=upstream)

    events = provider.stream("Hi")
    assert (await anext(events)).text == "one"
    await events.aclose()

    with pytest.raises(StopAsyncIteration):  # already closed, not merely abandoned
        await anext(upstream)
