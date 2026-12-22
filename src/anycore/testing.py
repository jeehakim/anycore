"""Test doubles for agents built on anycore.

:class:`FakeProvider` is a scripted :class:`~anycore.core.model.ModelProvider`
that needs no cloud account, network, or SDK. Use it to unit-test your agent
logic, or to try anycore before you have credentials::

    from anycore import AnyCore
    from anycore.testing import FakeProvider

    app = AnyCore(model=FakeProvider(["Hello from a fake model!"]))
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from anycore.core.tools import Tool
from anycore.core.types import (
    ChatResponse,
    Message,
    MessageLike,
    StreamEvent,
    ToolCall,
    Usage,
    coerce_messages,
)

__all__ = ["FakeProvider", "RecordedCall"]

Reply = str | Message | ChatResponse | Exception
"""A scripted reply: text, a message (e.g. with tool calls), a response, or an error to raise."""

Responder = Callable[[list[Message]], Reply]


@dataclass(frozen=True, slots=True)
class RecordedCall:
    """The arguments of one call made to a :class:`FakeProvider`."""

    messages: list[Message]
    tools: tuple[Tool, ...]
    options: dict[str, Any] = field(default_factory=dict)


class FakeProvider:
    """A deterministic, in-process model provider.

    Args:
        replies: What the "model" answers. Either a list of scripted replies,
            consumed one per call (the last one repeats once the script runs
            out), or a function mapping the conversation to a reply. With no
            script, the provider echoes the last user message.

    Attributes:
        calls: Every call received, in order, for assertions in tests.
    """

    name = "fake"

    def __init__(self, replies: Iterable[Reply] | Responder | None = None) -> None:
        self._responder: Responder | None = replies if callable(replies) else None
        self._script: list[Reply] = [] if callable(replies) or replies is None else list(replies)
        self._position = 0
        self.calls: list[RecordedCall] = []

    async def chat(
        self,
        messages: str | Sequence[MessageLike],
        *,
        tools: Sequence[Tool] | None = None,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        stop: Sequence[str] | None = None,
        **extra: Any,
    ) -> ChatResponse:
        """Return the next scripted reply."""
        conversation = coerce_messages(messages)
        options = {
            "system": system,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
            "stop": stop,
            **extra,
        }
        self.calls.append(
            RecordedCall(
                messages=conversation,
                tools=tuple(tools or ()),
                options={key: value for key, value in options.items() if value is not None},
            )
        )
        reply = self._next_reply(conversation)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, ChatResponse):
            return reply
        message = Message.assistant(reply) if isinstance(reply, str) else reply
        return ChatResponse(
            message=message,
            stop_reason="tool_use" if message.tool_calls else "end_turn",
            usage=Usage(
                input_tokens=sum(len(m.content.split()) for m in conversation),
                output_tokens=len(message.content.split()),
            ),
            model="fake",
        )

    async def stream(
        self,
        messages: str | Sequence[MessageLike],
        *,
        tools: Sequence[Tool] | None = None,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        stop: Sequence[str] | None = None,
        **extra: Any,
    ) -> AsyncIterator[StreamEvent]:
        """Stream the next scripted reply word by word."""
        response = await self.chat(
            messages,
            tools=tools,
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            stop=stop,
            **extra,
        )
        words = response.text.split(" ") if response.text else []
        for index, word in enumerate(words):
            yield StreamEvent(type="text", text=word if index == len(words) - 1 else f"{word} ")
        for call in response.tool_calls:
            yield StreamEvent(type="tool_call", tool_call=call)
        yield StreamEvent(type="done", response=response)

    def _next_reply(self, conversation: list[Message]) -> Reply:
        if self._responder is not None:
            return self._responder(conversation)
        if not self._script:
            last_user = next((m.content for m in reversed(conversation) if m.role == "user"), "")
            return f"echo: {last_user}"
        reply = self._script[min(self._position, len(self._script) - 1)]
        self._position += 1
        return reply

    @staticmethod
    def tool_call(name: str, arguments: dict[str, Any] | None = None, *, id: str = "") -> Message:
        """Build a scripted assistant reply that calls one tool."""
        call_id = id or f"call_{name}"
        return Message.assistant(tool_calls=[ToolCall(call_id, name, dict(arguments or {}))])
