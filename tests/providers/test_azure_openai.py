"""Tests for AzureOpenAIProvider, with the OpenAI client mocked."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

openai = pytest.importorskip("openai")
import httpx
from openai.types.chat import ChatCompletion, ChatCompletionChunk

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
from anycore.providers.azure_openai import AzureOpenAIProvider

DEPLOYMENT = "my-gpt-deployment"

WEATHER = Tool(
    name="get_weather",
    description="Get the weather.",
    parameters={"type": "object", "properties": {"city": {"type": "string"}}},
)


def completion(message: dict[str, Any], finish_reason: str = "stop") -> ChatCompletion:
    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-test",
            "choices": [{"index": 0, "finish_reason": finish_reason, "message": message}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16},
        }
    )


def chunk(
    delta: dict[str, Any] | None = None,
    finish_reason: str | None = None,
    usage: dict[str, int] | None = None,
) -> ChatCompletionChunk:
    choices = (
        [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish_reason}]
    )
    return ChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gpt-test",
            "choices": choices,
            "usage": usage,
        }
    )


async def as_stream(chunks: list[ChatCompletionChunk]) -> AsyncIterator[ChatCompletionChunk]:
    for item in chunks:
        yield item


def make_provider(**kwargs: Any) -> tuple[AzureOpenAIProvider, MagicMock]:
    client = MagicMock()
    client.chat.completions.create = AsyncMock(
        return_value=completion({"role": "assistant", "content": "Hello!"})
    )
    return AzureOpenAIProvider(model=DEPLOYMENT, client=client, **kwargs), client


def api_error(error_type: type[Exception], status: int) -> Exception:
    response = httpx.Response(status, request=httpx.Request("POST", "https://example.test"))
    return error_type("provider said no", response=response, body=None)  # type: ignore[call-arg]


def test_implements_the_protocol() -> None:
    assert isinstance(make_provider()[0], ModelProvider)


def test_deployment_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AZURE_OPENAI_DEPLOYMENT", raising=False)
    with pytest.raises(ConfigurationError, match="AZURE_OPENAI_DEPLOYMENT"):
        AzureOpenAIProvider(client=MagicMock())


def test_endpoint_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    with pytest.raises(ConfigurationError, match="AZURE_OPENAI_ENDPOINT"):
        AzureOpenAIProvider(model=DEPLOYMENT, api_key="k")


def test_api_key_authentication(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    provider = AzureOpenAIProvider(
        model=DEPLOYMENT, azure_endpoint="https://example.openai.azure.com", api_key="secret"
    )
    assert isinstance(provider.client, openai.AsyncAzureOpenAI)
    assert provider.client.api_key == "secret"


async def test_azure_identity_authentication(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("azure.identity")
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)

    class StaticCredential:
        def get_token(self, *scopes: str, **kwargs: Any) -> Any:
            assert scopes == ("https://cognitiveservices.azure.com/.default",)
            return MagicMock(token="entra-token", expires_on=2**31)

    provider = AzureOpenAIProvider(
        model=DEPLOYMENT,
        azure_endpoint="https://example.openai.azure.com",
        credential=StaticCredential(),
    )
    token_provider = provider.client._azure_ad_token_provider
    assert await token_provider() == "entra-token"


async def test_custom_token_provider_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    provider = AzureOpenAIProvider(
        model=DEPLOYMENT,
        azure_endpoint="https://example.openai.azure.com",
        azure_ad_token_provider=lambda: "my-token",
    )
    assert provider.client._azure_ad_token_provider() == "my-token"


async def test_chat_parses_text_usage_and_stop_reason() -> None:
    provider, _ = make_provider()
    response = await provider.chat("Hi")

    assert response.text == "Hello!"
    assert response.stop_reason == "end_turn"
    assert (response.usage.input_tokens, response.usage.output_tokens) == (11, 5)
    assert response.model == "gpt-test"
    assert isinstance(response.raw, ChatCompletion)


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

    request = client.chat.completions.create.call_args.kwargs
    assert request["model"] == DEPLOYMENT
    assert request["messages"] == [
        {"role": "system", "content": "From argument.\n\nFrom messages."},
        {"role": "user", "content": "Hi"},
    ]
    assert request["max_completion_tokens"] == 256  # constructor default
    assert request["temperature"] == 0.7  # per-call override wins
    assert request["top_p"] == 0.9
    assert request["stop"] == ["END"]
    assert request["seed"] == 7
    assert request["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather.",
                "parameters": WEATHER.parameters,
            },
        }
    ]


async def test_request_omits_optional_fields_when_unset() -> None:
    provider, client = make_provider()
    await provider.chat("Hi")
    assert set(client.chat.completions.create.call_args.kwargs) == {"model", "messages"}


async def test_tool_conversation_is_converted() -> None:
    provider, client = make_provider()
    await provider.chat(
        [
            Message.user("Weather?"),
            Message.assistant("", [ToolCall("call_1", "get_weather", {"city": "Seoul"})]),
            Message.tool("Sunny", tool_call_id="call_1", name="get_weather"),
        ]
    )

    messages = client.chat.completions.create.call_args.kwargs["messages"]
    assert messages[1] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Seoul"}'},
            }
        ],
    }
    assert messages[2] == {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"}


async def test_chat_parses_tool_calls() -> None:
    provider, client = make_provider()
    client.chat.completions.create.return_value = completion(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Seoul"}'},
                }
            ],
        },
        finish_reason="tool_calls",
    )
    response = await provider.chat("Weather?", tools=[WEATHER])

    assert response.stop_reason == "tool_use"
    assert response.text == ""
    assert response.tool_calls == (ToolCall("call_1", "get_weather", {"city": "Seoul"}),)


async def test_malformed_tool_arguments_are_surfaced_not_raised() -> None:
    provider, client = make_provider()
    client.chat.completions.create.return_value = completion(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": "t", "arguments": "{oops"}}
            ],
        },
        finish_reason="tool_calls",
    )
    response = await provider.chat("x")
    assert response.tool_calls[0].arguments == {"_malformed_arguments": "{oops"}


async def test_stream_yields_text_tool_calls_and_a_final_response() -> None:
    provider, client = make_provider()

    client.chat.completions.create.return_value = as_stream(
        [
            chunk(),  # Azure sends a choice-less prompt-filter chunk first
            chunk({"role": "assistant", "content": "Let me "}),
            chunk({"content": "check."}),
            chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"ci'},
                        }
                    ]
                }
            ),
            chunk({"tool_calls": [{"index": 0, "function": {"arguments": 'ty": "Seoul"}'}}]}),
            chunk({}, finish_reason="tool_calls"),
            chunk(usage={"prompt_tokens": 20, "completion_tokens": 9, "total_tokens": 29}),
        ]
    )

    events = [event async for event in provider.stream("Weather?", tools=[WEATHER])]

    request = client.chat.completions.create.call_args.kwargs
    assert request["stream"] is True
    assert request["stream_options"] == {"include_usage": True}

    assert [event.type for event in events] == ["text", "text", "tool_call", "done"]
    assert events[2].tool_call == ToolCall("call_1", "get_weather", {"city": "Seoul"})
    final = events[-1].response
    assert final is not None
    assert final.text == "Let me check."
    assert final.stop_reason == "tool_use"
    assert final.usage.total_tokens == 29
    assert json.dumps(final.message.to_dict())  # JSON-safe for session stores


@pytest.mark.parametrize(
    ("error_type", "status", "expected"),
    [
        (openai.AuthenticationError, 401, AuthenticationError),
        (openai.PermissionDeniedError, 403, AuthenticationError),
        (openai.RateLimitError, 429, RateLimitError),
        (openai.NotFoundError, 404, ModelNotFoundError),
        (openai.BadRequestError, 400, InvalidRequestError),
        (openai.InternalServerError, 500, ProviderUnavailableError),
    ],
)
async def test_api_errors_are_translated(
    error_type: type[Exception], status: int, expected: type[Exception]
) -> None:
    provider, client = make_provider()
    client.chat.completions.create.side_effect = api_error(error_type, status)

    with pytest.raises(expected) as raised:
        await provider.chat("Hi")

    error = raised.value
    assert error.provider == "azure_openai"  # type: ignore[attr-defined]
    assert error.status_code == status  # type: ignore[attr-defined]
    assert isinstance(error.__cause__, error_type)


async def test_connection_errors_are_retryable() -> None:
    provider, client = make_provider()
    client.chat.completions.create.side_effect = openai.APIConnectionError(
        request=httpx.Request("POST", "https://example.test")
    )
    with pytest.raises(ProviderUnavailableError) as raised:
        await provider.chat("Hi")
    assert raised.value.retryable is True


async def test_upstream_stream_is_closed_when_the_consumer_stops_early() -> None:
    provider, client = make_provider()
    upstream = as_stream([chunk({"content": "one"}), chunk({"content": "two"}, "stop")])
    client.chat.completions.create = AsyncMock(return_value=upstream)

    events = provider.stream("Hi")
    assert (await anext(events)).text == "one"
    await events.aclose()

    with pytest.raises(StopAsyncIteration):  # already closed, not merely abandoned
        await anext(upstream)
