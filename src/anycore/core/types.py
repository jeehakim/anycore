"""Provider-neutral data types.

These small, immutable dataclasses are the common language between your agent
code, the runtime, and every cloud provider. A provider's only job is to convert
them to and from its native wire format.

All types round-trip through plain JSON-safe dicts (``to_dict`` / ``from_dict``),
which is what makes pluggable session stores trivial to write.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

__all__ = [
    "ChatResponse",
    "Message",
    "MessageLike",
    "Role",
    "StopReason",
    "StreamEvent",
    "ToolCall",
    "Usage",
    "coerce_messages",
]

Role = Literal["system", "user", "assistant", "tool"]

StopReason = Literal[
    "end_turn",  # the model finished its answer
    "tool_use",  # the model is asking for tool results
    "max_tokens",  # the output token limit was reached
    "stop_sequence",  # a configured stop sequence was produced
    "content_filter",  # a safety system blocked or truncated the output
    "other",
]

_ROLES: frozenset[str] = frozenset({"system", "user", "assistant", "tool"})


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A request from the model to call a tool.

    Attributes:
        id: Identifier used to match the tool result back to this call.
        name: Name of the tool to call.
        arguments: Parsed JSON arguments.
        extra: Opaque provider data that must be echoed back on the next turn
            (for example Gemini thought signatures). JSON-safe; never interpret it.
    """

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dict."""
        data: dict[str, Any] = {"id": self.id, "name": self.name, "arguments": self.arguments}
        if self.extra:
            data["extra"] = self.extra
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolCall:
        """Build from a dict in anycore or OpenAI (``{"function": {...}}``) form."""
        function = data.get("function")
        if isinstance(function, Mapping):
            name, arguments = function.get("name", ""), function.get("arguments")
        else:
            name, arguments = data.get("name", ""), data.get("arguments")
        if isinstance(arguments, str):
            arguments = parse_arguments(arguments)
        return cls(
            id=str(data.get("id", "")),
            name=str(name),
            arguments=dict(arguments) if isinstance(arguments, Mapping) else {},
            extra=dict(data.get("extra") or {}),
        )


def parse_arguments(raw: str | None) -> dict[str, Any]:
    """Parse tool-call arguments emitted by a model as a JSON string.

    Models occasionally produce invalid JSON. Rather than failing the whole
    turn, the raw text is surfaced under ``_malformed_arguments`` so the tool
    call fails visibly and the model can correct itself on the next step.
    """
    if not raw or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {"_malformed_arguments": raw}
    return parsed if isinstance(parsed, dict) else {"_malformed_arguments": raw}


@dataclass(frozen=True, slots=True)
class Message:
    """One turn of a conversation.

    Prefer the constructors: :meth:`system`, :meth:`user`, :meth:`assistant`
    and :meth:`tool`.

    Attributes:
        role: Who produced the message.
        content: Text content (may be empty for assistant turns that only call tools).
        tool_calls: Tool calls requested by the assistant.
        tool_call_id: For ``role="tool"``: the id of the call this result answers.
        name: For ``role="tool"``: the name of the tool that produced the result.
    """

    role: Role
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        if self.role not in _ROLES:
            raise ValueError(f"Invalid role {self.role!r}; expected one of {sorted(_ROLES)}")
        if not isinstance(self.tool_calls, tuple):
            object.__setattr__(self, "tool_calls", tuple(self.tool_calls))

    @classmethod
    def system(cls, content: str) -> Message:
        """Create a system message."""
        return cls(role="system", content=content)

    @classmethod
    def user(cls, content: str) -> Message:
        """Create a user message."""
        return cls(role="user", content=content)

    @classmethod
    def assistant(cls, content: str = "", tool_calls: Sequence[ToolCall] = ()) -> Message:
        """Create an assistant message, optionally carrying tool calls."""
        return cls(role="assistant", content=content, tool_calls=tuple(tool_calls))

    @classmethod
    def tool(cls, content: str, *, tool_call_id: str, name: str | None = None) -> Message:
        """Create a tool-result message answering the call ``tool_call_id``."""
        return cls(role="tool", content=content, tool_call_id=tool_call_id, name=name)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dict (omitting empty optional fields)."""
        data: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            data["tool_calls"] = [call.to_dict() for call in self.tool_calls]
        if self.tool_call_id is not None:
            data["tool_call_id"] = self.tool_call_id
        if self.name is not None:
            data["name"] = self.name
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Message:
        """Build from a dict.

        Accepts the output of :meth:`to_dict` as well as common OpenAI-style
        shapes, including content given as a list of text parts.
        """
        if "role" not in data:
            raise ValueError(f"Message dict is missing 'role': {dict(data)!r}")
        return cls(
            role=data["role"],
            content=_content_to_text(data.get("content")),
            tool_calls=tuple(ToolCall.from_dict(call) for call in data.get("tool_calls") or ()),
            tool_call_id=data.get("tool_call_id"),
            name=data.get("name"),
        )


MessageLike = Message | Mapping[str, Any]
"""Anything accepted where a message is expected: a :class:`Message` or a role/content dict."""


def coerce_messages(messages: str | MessageLike | Sequence[MessageLike]) -> list[Message]:
    """Normalize user input into a list of :class:`Message`.

    Accepts a bare string (treated as one user message), a single message, or a
    sequence mixing :class:`Message` objects and role/content dicts.
    """
    if isinstance(messages, str):
        return [Message.user(messages)]
    if isinstance(messages, Message):
        return [messages]
    if isinstance(messages, Mapping):
        return [Message.from_dict(messages)]
    return [m if isinstance(m, Message) else Message.from_dict(m) for m in messages]


def _content_to_text(content: Any) -> str:
    """Flatten string / list-of-parts content into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, Mapping) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    return str(content)


@dataclass(frozen=True, slots=True)
class Usage:
    """Token accounting for one or more model calls."""

    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        """Input plus output tokens."""
        return self.input_tokens + self.output_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


@dataclass(frozen=True, slots=True)
class ChatResponse:
    """A complete model response.

    Attributes:
        message: The assistant message (text and/or tool calls). Append it to the
            conversation as-is to continue the dialogue.
        stop_reason: Why the model stopped, normalized across providers.
        usage: Token usage for this call.
        model: The model identifier that served the request.
        raw: The provider's native response object, as an escape hatch.
            ``None`` for responses assembled from a stream.
    """

    message: Message
    stop_reason: StopReason = "end_turn"
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    raw: Any = field(default=None, repr=False, compare=False)

    @property
    def text(self) -> str:
        """The assistant's text content."""
        return self.message.content

    @property
    def tool_calls(self) -> tuple[ToolCall, ...]:
        """Tool calls requested by the assistant."""
        return self.message.tool_calls


@dataclass(frozen=True, slots=True)
class StreamEvent:
    """One event of a streamed model response.

    The ``type`` field tells you which attribute is populated:

    - ``"text"``: ``text`` holds the next text delta.
    - ``"tool_call"``: ``tool_call`` holds a fully assembled tool call.
    - ``"done"``: ``response`` holds the final :class:`ChatResponse`. Always the last event.
    """

    type: Literal["text", "tool_call", "done"]
    text: str = ""
    tool_call: ToolCall | None = None
    response: ChatResponse | None = None
