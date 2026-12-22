"""The ``ModelProvider`` protocol: the one abstraction that makes multi-cloud easy.

A provider turns provider-neutral :class:`~anycore.core.types.Message` objects
into one cloud's wire format and back. Anything with these two methods is a
provider; no base class or registration is required.

To add a new cloud, implement ``chat`` and ``stream`` and you are done. See
``docs/architecture.md`` for a walkthrough.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any, Protocol, runtime_checkable

from anycore.core.tools import Tool
from anycore.core.types import ChatResponse, MessageLike, StreamEvent

__all__ = ["ModelProvider"]


@runtime_checkable
class ModelProvider(Protocol):
    """Minimal interface every cloud LLM provider implements.

    Both methods take the same arguments:

    Args:
        messages: The conversation so far. A plain string is treated as a single
            user message; role/content dicts are accepted alongside
            :class:`~anycore.core.types.Message` objects.
        tools: Tools the model may call.
        system: System prompt. Combined with any ``role="system"`` messages.
        temperature: Sampling temperature.
        max_tokens: Maximum number of tokens to generate.
        top_p: Nucleus sampling probability mass.
        stop: Sequences that end generation when produced.
        **extra: Provider-specific options, merged into the native request
            unchanged (for example ``guardrailConfig`` on Bedrock or
            ``response_format`` on Azure OpenAI).

    Raises:
        ProviderError: (or a subclass) when the provider call fails.
    """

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
        """Send the conversation and return the complete response."""
        ...

    def stream(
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
        """Send the conversation and yield the response incrementally.

        Yields ``"text"`` events for text deltas, ``"tool_call"`` events for each
        complete tool call, and finally exactly one ``"done"`` event carrying the
        assembled :class:`~anycore.core.types.ChatResponse`.
        """
        ...
