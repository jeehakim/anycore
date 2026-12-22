"""Tests for the ModelProvider protocol and the FakeProvider reference implementation."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any

import pytest

from anycore import ChatResponse, Message, ModelProvider, RateLimitError, StreamEvent, ToolCall
from anycore.testing import FakeProvider


def test_fake_provider_satisfies_the_protocol() -> None:
    assert isinstance(FakeProvider(), ModelProvider)


def test_any_object_with_chat_and_stream_is_a_provider() -> None:
    class Minimal:
        async def chat(self, messages: Any, **options: Any) -> ChatResponse:
            return ChatResponse(message=Message.assistant("ok"))

        async def stream(self, messages: Any, **options: Any) -> AsyncIterator[StreamEvent]:
            yield StreamEvent(type="done", response=await self.chat(messages))

    assert isinstance(Minimal(), ModelProvider)
    assert not isinstance(object(), ModelProvider)


async def test_fake_provider_echoes_by_default() -> None:
    response = await FakeProvider().chat([Message.system("be nice"), Message.user("ping")])
    assert response.text == "echo: ping"
    assert response.stop_reason == "end_turn"


async def test_fake_provider_replays_a_script_then_repeats_the_last_reply() -> None:
    provider = FakeProvider(["one", "two"])
    replies = [(await provider.chat("x")).text for _ in range(3)]
    assert replies == ["one", "two", "two"]


async def test_fake_provider_accepts_a_responder_function() -> None:
    def responder(messages: Sequence[Message]) -> str:
        return f"{len(messages)} messages"

    assert (await FakeProvider(responder).chat("a")).text == "1 messages"


async def test_fake_provider_scripts_tool_calls_and_errors() -> None:
    provider = FakeProvider(
        [
            FakeProvider.tool_call("add", {"a": 1}),
            RateLimitError("slow down", provider="fake"),
        ]
    )
    response = await provider.chat("x")
    assert response.stop_reason == "tool_use"
    assert response.tool_calls == (ToolCall("call_add", "add", {"a": 1}),)
    with pytest.raises(RateLimitError):
        await provider.chat("x")


async def test_fake_provider_records_calls() -> None:
    provider = FakeProvider()
    await provider.chat("hi", system="be brief", temperature=0.2, custom_flag=True)
    call = provider.calls[0]
    assert call.messages == [Message.user("hi")]
    assert call.options == {"system": "be brief", "temperature": 0.2, "custom_flag": True}


async def test_stream_ends_with_exactly_one_done_event() -> None:
    provider = FakeProvider([Message.assistant("two words", [ToolCall("c1", "t", {"k": 1})])])
    events = [event async for event in provider.stream("x")]

    assert [event.type for event in events] == ["text", "text", "tool_call", "done"]
    assert "".join(event.text for event in events) == "two words"
    final = events[-1].response
    assert final is not None
    assert final.text == "two words"
    assert final.tool_calls == (ToolCall("c1", "t", {"k": 1}),)
