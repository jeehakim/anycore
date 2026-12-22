"""Tests for the provider-neutral data types."""

from __future__ import annotations

import json

import pytest

from anycore import ChatResponse, Message, ToolCall, Usage
from anycore.core.types import coerce_messages


def test_message_constructors_set_roles() -> None:
    assert Message.system("s").role == "system"
    assert Message.user("u").role == "user"
    assert Message.assistant("a").role == "assistant"
    tool = Message.tool("42", tool_call_id="call_1", name="add")
    assert (tool.role, tool.tool_call_id, tool.name) == ("tool", "call_1", "add")


def test_message_rejects_unknown_role() -> None:
    with pytest.raises(ValueError, match="Invalid role"):
        Message(role="robot")  # type: ignore[arg-type]


def test_message_round_trips_through_json() -> None:
    original = Message.assistant(
        "thinking",
        [ToolCall("call_1", "search", {"q": "anycore"}, extra={"thought_signature": "abc"})],
    )
    restored = Message.from_dict(json.loads(json.dumps(original.to_dict())))
    assert restored == original


def test_to_dict_omits_empty_optional_fields() -> None:
    assert Message.user("hi").to_dict() == {"role": "user", "content": "hi"}


def test_from_dict_accepts_openai_style_tool_calls() -> None:
    message = Message.from_dict(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_9",
                    "type": "function",
                    "function": {"name": "add", "arguments": '{"a": 1, "b": 2}'},
                }
            ],
        }
    )
    assert message.content == ""
    assert message.tool_calls == (ToolCall("call_9", "add", {"a": 1, "b": 2}),)


@pytest.mark.parametrize(
    "content",
    [
        [{"type": "text", "text": "Hello, "}, {"type": "text", "text": "world"}],
        [{"text": "Hello, "}, {"text": "world"}],
        ["Hello, ", "world"],
    ],
)
def test_from_dict_flattens_content_parts(content: list[object]) -> None:
    assert Message.from_dict({"role": "user", "content": content}).content == "Hello, world"


def test_from_dict_requires_role() -> None:
    with pytest.raises(ValueError, match="missing 'role'"):
        Message.from_dict({"content": "hi"})


def test_coerce_messages_accepts_strings_dicts_and_messages() -> None:
    assert coerce_messages("hi") == [Message.user("hi")]
    assert coerce_messages(Message.user("hi")) == [Message.user("hi")]
    assert coerce_messages({"role": "user", "content": "hi"}) == [Message.user("hi")]
    mixed = coerce_messages([{"role": "system", "content": "s"}, Message.user("u")])
    assert [m.role for m in mixed] == ["system", "user"]


def test_usage_adds_and_totals() -> None:
    total = Usage(10, 5) + Usage(1, 2)
    assert (total.input_tokens, total.output_tokens, total.total_tokens) == (11, 7, 18)


def test_chat_response_shortcuts() -> None:
    call = ToolCall("c", "t")
    response = ChatResponse(message=Message.assistant("hello", [call]), stop_reason="tool_use")
    assert response.text == "hello"
    assert response.tool_calls == (call,)


@pytest.mark.parametrize("arguments", ["{bad json", "[1, 2]", ["not", "a", "mapping"]])
def test_from_dict_tolerates_malformed_tool_arguments(arguments: object) -> None:
    message = Message.from_dict(
        {
            "role": "assistant",
            "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": arguments}}],
        }
    )
    call = message.tool_calls[0]
    assert call.name == "f"
    if isinstance(arguments, str):
        assert call.arguments == {"_malformed_arguments": arguments}
    else:
        assert call.arguments == {}
