"""Tests for BedrockProvider, with the boto3 client mocked."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

pytest.importorskip("boto3")
from botocore.exceptions import ClientError, NoCredentialsError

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
from anycore.providers.bedrock import BedrockProvider

MODEL = "global.anthropic.claude-sonnet-5"

WEATHER = Tool(
    name="get_weather",
    description="Get the weather.",
    parameters={"type": "object", "properties": {"city": {"type": "string"}}},
)


def converse_response(content: list[dict[str, Any]], stop_reason: str = "end_turn") -> dict:
    return {
        "output": {"message": {"role": "assistant", "content": content}},
        "stopReason": stop_reason,
        "usage": {"inputTokens": 12, "outputTokens": 7, "totalTokens": 19},
    }


def make_provider(**kwargs: Any) -> tuple[BedrockProvider, MagicMock]:
    client = MagicMock()
    client.converse.return_value = converse_response([{"text": "Hello!"}])
    return BedrockProvider(model_id=MODEL, client=client, **kwargs), client


def client_error(code: str, message: str = "nope", status: int = 400) -> ClientError:
    return ClientError(
        {
            "Error": {"Code": code, "Message": message},
            "ResponseMetadata": {"HTTPStatusCode": status},
        },
        "Converse",
    )


def test_implements_the_protocol() -> None:
    assert isinstance(make_provider()[0], ModelProvider)


def test_model_id_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BEDROCK_MODEL_ID", raising=False)
    with pytest.raises(ConfigurationError, match="BEDROCK_MODEL_ID"):
        BedrockProvider(client=MagicMock())


def test_model_id_falls_back_to_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BEDROCK_MODEL_ID", "from-env")
    assert BedrockProvider(client=MagicMock()).model_id == "from-env"


async def test_chat_parses_text_usage_and_stop_reason() -> None:
    provider, _ = make_provider()
    response = await provider.chat("Hi")

    assert response.text == "Hello!"
    assert response.stop_reason == "end_turn"
    assert (response.usage.input_tokens, response.usage.output_tokens) == (12, 7)
    assert response.model == MODEL
    assert response.raw["stopReason"] == "end_turn"


async def test_request_carries_system_inference_config_tools_and_extras() -> None:
    provider, client = make_provider(max_tokens=256, temperature=0.1)
    await provider.chat(
        [Message.system("From messages."), Message.user("Hi")],
        system="From argument.",
        tools=[WEATHER],
        temperature=0.7,
        top_p=0.9,
        stop=["END"],
        guardrailConfig={"guardrailIdentifier": "g-1", "guardrailVersion": "1"},
    )

    request = client.converse.call_args.kwargs
    assert request["modelId"] == MODEL
    assert request["system"] == [{"text": "From argument.\n\nFrom messages."}]
    assert request["messages"] == [{"role": "user", "content": [{"text": "Hi"}]}]
    assert request["inferenceConfig"] == {
        "maxTokens": 256,  # constructor default
        "temperature": 0.7,  # per-call override wins
        "topP": 0.9,
        "stopSequences": ["END"],
    }
    assert request["toolConfig"] == {
        "tools": [
            {
                "toolSpec": {
                    "name": "get_weather",
                    "description": "Get the weather.",
                    "inputSchema": {"json": WEATHER.parameters},
                }
            }
        ]
    }
    assert request["guardrailConfig"]["guardrailIdentifier"] == "g-1"


async def test_request_omits_optional_sections_when_unset() -> None:
    provider, client = make_provider()
    await provider.chat("Hi")
    assert set(client.converse.call_args.kwargs) == {"modelId", "messages"}


async def test_tool_conversation_is_converted_to_alternating_turns() -> None:
    provider, client = make_provider()
    await provider.chat(
        [
            Message.user("Weather in Seoul and Busan?"),
            Message.assistant(
                "Checking.",
                [
                    ToolCall("t1", "get_weather", {"city": "Seoul"}),
                    ToolCall("t2", "get_weather", {"city": "Busan"}),
                ],
            ),
            Message.tool("Sunny", tool_call_id="t1", name="get_weather"),
            Message.tool("Rainy", tool_call_id="t2", name="get_weather"),
        ]
    )

    messages = client.converse.call_args.kwargs["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[1]["content"] == [
        {"text": "Checking."},
        {"toolUse": {"toolUseId": "t1", "name": "get_weather", "input": {"city": "Seoul"}}},
        {"toolUse": {"toolUseId": "t2", "name": "get_weather", "input": {"city": "Busan"}}},
    ]
    # Both tool results are merged into a single user turn, as Converse requires.
    assert messages[2]["content"] == [
        {"toolResult": {"toolUseId": "t1", "content": [{"text": "Sunny"}]}},
        {"toolResult": {"toolUseId": "t2", "content": [{"text": "Rainy"}]}},
    ]


async def test_chat_parses_tool_calls() -> None:
    provider, client = make_provider()
    client.converse.return_value = converse_response(
        [
            {"text": "Let me check."},
            {"toolUse": {"toolUseId": "t1", "name": "get_weather", "input": {"city": "Seoul"}}},
        ],
        stop_reason="tool_use",
    )
    response = await provider.chat("Weather?", tools=[WEATHER])

    assert response.stop_reason == "tool_use"
    assert response.text == "Let me check."
    assert response.tool_calls == (ToolCall("t1", "get_weather", {"city": "Seoul"}),)


async def test_stream_yields_text_tool_calls_and_a_final_response() -> None:
    provider, client = make_provider()
    client.converse_stream.return_value = {
        "stream": iter(
            [
                {"messageStart": {"role": "assistant"}},
                {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "Let me "}}},
                {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "check."}}},
                {"contentBlockStop": {"contentBlockIndex": 0}},
                {
                    "contentBlockStart": {
                        "contentBlockIndex": 1,
                        "start": {"toolUse": {"toolUseId": "t1", "name": "get_weather"}},
                    }
                },
                {
                    "contentBlockDelta": {
                        "contentBlockIndex": 1,
                        "delta": {"toolUse": {"input": '{"ci'}},
                    }
                },
                {
                    "contentBlockDelta": {
                        "contentBlockIndex": 1,
                        "delta": {"toolUse": {"input": 'ty": "Seoul"}'}},
                    }
                },
                {"contentBlockStop": {"contentBlockIndex": 1}},
                {"messageStop": {"stopReason": "tool_use"}},
                {"metadata": {"usage": {"inputTokens": 20, "outputTokens": 9}}},
            ]
        )
    }

    events = [event async for event in provider.stream("Weather?", tools=[WEATHER])]

    assert [event.type for event in events] == ["text", "text", "tool_call", "done"]
    assert events[2].tool_call == ToolCall("t1", "get_weather", {"city": "Seoul"})
    final = events[-1].response
    assert final is not None
    assert final.text == "Let me check."
    assert final.tool_calls == (ToolCall("t1", "get_weather", {"city": "Seoul"}),)
    assert final.stop_reason == "tool_use"
    assert final.usage.total_tokens == 29


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("ThrottlingException", RateLimitError),
        ("AccessDeniedException", AuthenticationError),
        ("ExpiredTokenException", AuthenticationError),
        ("ValidationException", InvalidRequestError),
        ("ResourceNotFoundException", ModelNotFoundError),
        ("ServiceUnavailableException", ProviderUnavailableError),
        ("ModelTimeoutException", ProviderUnavailableError),
    ],
)
async def test_client_errors_are_translated(code: str, expected: type[Exception]) -> None:
    provider, client = make_provider()
    client.converse.side_effect = client_error(code, status=418)

    with pytest.raises(expected) as raised:
        await provider.chat("Hi")

    error = raised.value
    assert error.provider == "bedrock"  # type: ignore[attr-defined]
    assert error.status_code == 418  # type: ignore[attr-defined]
    assert isinstance(error.__cause__, ClientError)


async def test_on_demand_validation_error_suggests_an_inference_profile() -> None:
    provider, client = make_provider()
    client.converse.side_effect = client_error(
        "ValidationException",
        "Invocation of model ID x with on-demand throughput isn't supported.",
    )
    with pytest.raises(InvalidRequestError, match="inference profile"):
        await provider.chat("Hi")


async def test_missing_credentials_are_reported_clearly() -> None:
    provider, client = make_provider()
    client.converse.side_effect = NoCredentialsError()
    with pytest.raises(AuthenticationError, match="aws configure"):
        await provider.chat("Hi")


async def test_errors_while_streaming_are_translated() -> None:
    provider, client = make_provider()

    def failing_stream() -> Any:
        yield {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "partial"}}}
        raise client_error("ThrottlingException", status=429)

    client.converse_stream.return_value = {"stream": failing_stream()}

    received = []
    with pytest.raises(RateLimitError):
        async for event in provider.stream("Hi"):
            received.append(event)
    assert [event.text for event in received] == ["partial"]


async def test_unrelated_exceptions_are_not_swallowed() -> None:
    provider, client = make_provider()
    client.converse.side_effect = ZeroDivisionError("a bug, not a provider error")
    with pytest.raises(ZeroDivisionError):
        await provider.chat("Hi")


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("throttlingException", RateLimitError),
        ("modelStreamErrorException", ProviderUnavailableError),
        ("serviceUnavailableException", ProviderUnavailableError),
        ("validationException", InvalidRequestError),
    ],
)
async def test_event_stream_error_codes_are_recognized(
    code: str, expected: type[Exception]
) -> None:
    """Errors raised inside a ConverseStream event stream are named in camelCase."""
    provider, client = make_provider()

    def failing_stream() -> Any:
        yield {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "partial"}}}
        raise client_error(code)

    client.converse_stream.return_value = {"stream": failing_stream()}
    with pytest.raises(expected):
        async for _ in provider.stream("Hi"):
            pass


async def test_blank_text_is_never_sent() -> None:
    """Converse rejects blank text blocks and empty tool descriptions."""
    provider, client = make_provider()
    await provider.chat(
        [
            Message.user("Run it"),
            Message.assistant("  ", [ToolCall("t1", "noop", {})]),
            Message.tool("", tool_call_id="t1", name="noop"),
        ],
        tools=[Tool(name="noop", description="", parameters={"type": "object"})],
    )

    request = client.converse.call_args.kwargs
    assert request["messages"][1]["content"] == [
        {"toolUse": {"toolUseId": "t1", "name": "noop", "input": {}}}
    ]
    assert request["messages"][2]["content"][0]["toolResult"]["content"] == [
        {"text": "(no output)"}
    ]
    assert request["toolConfig"]["tools"][0]["toolSpec"]["description"] == "noop"


async def test_missing_tool_config_error_explains_the_fix() -> None:
    provider, client = make_provider()
    client.converse.side_effect = client_error(
        "ValidationException", "The toolConfig field must be defined when using toolUse."
    )
    with pytest.raises(InvalidRequestError, match="pass the same tools"):
        await provider.chat("Hi")
