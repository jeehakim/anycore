"""Helpers shared by the built-in providers."""

from __future__ import annotations

import contextlib
import importlib
import os
import uuid
from collections.abc import Callable, Iterator, Sequence
from types import ModuleType
from typing import Any

from anycore.core.errors import ConfigurationError, MissingDependencyError, ProviderError
from anycore.core.types import (
    Message,
    MessageLike,
    StopReason,
    coerce_messages,
    parse_arguments,
)

__all__ = [
    "first_set",
    "new_tool_call_id",
    "parse_arguments",
    "require",
    "resolve_model",
    "split_system",
    "stop_reason_for",
    "translate_errors",
]


def require(module: str, *, extra: str) -> ModuleType:
    """Import an optional dependency or raise an actionable error."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise MissingDependencyError(module.split(".")[0], extra) from exc


def resolve_model(explicit: str | None, env_var: str, *, provider: str, argument: str) -> str:
    """Pick the model from the constructor argument or its environment variable."""
    model = explicit or os.environ.get(env_var)
    if not model:
        raise ConfigurationError(
            f"No model configured for {provider}. Pass {argument}=... "
            f"or set the {env_var} environment variable."
        )
    return model


def split_system(
    messages: str | Sequence[MessageLike], system: str | None
) -> tuple[str | None, list[Message]]:
    """Separate system instructions from the conversation.

    Returns the combined system prompt (the ``system`` argument followed by any
    ``role="system"`` messages) and the remaining messages in order.
    """
    parts: list[str] = [system] if system else []
    conversation: list[Message] = []
    for message in coerce_messages(messages):
        if message.role == "system":
            if message.content:
                parts.append(message.content)
        else:
            conversation.append(message)
    return ("\n\n".join(parts) or None), conversation


def first_set(*values: Any) -> Any:
    """Return the first value that is not ``None`` (per-call option, then default)."""
    return next((value for value in values if value is not None), None)


def new_tool_call_id() -> str:
    """Generate an id for providers that do not assign one to tool calls."""
    return f"call_{uuid.uuid4().hex[:24]}"


def stop_reason_for(reason: StopReason, has_tool_calls: bool) -> StopReason:
    """Report ``tool_use`` whenever the model asked for tools, whatever the provider said."""
    return "tool_use" if has_tool_calls and reason == "end_turn" else reason


@contextlib.contextmanager
def translate_errors(translate: Callable[[Exception], ProviderError | None]) -> Iterator[None]:
    """Re-raise SDK exceptions as anycore errors, keeping the original as ``__cause__``.

    ``translate`` returns the anycore error for an SDK exception, or ``None`` to
    let an unrelated exception (a bug, a cancelled task) propagate untouched.
    """
    try:
        yield
    except ProviderError:
        raise
    except Exception as exc:
        translated = translate(exc)
        if translated is None:
            raise
        raise translated from exc
