"""The per-invocation context handed to the entrypoint."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from anycore.core.model import ModelProvider
from anycore.core.session import Session

__all__ = ["Context"]


@dataclass(frozen=True, slots=True)
class Context:
    """Everything an entrypoint needs besides the payload.

    Attributes:
        model: The runtime's model provider. Swap clouds by swapping this object.
        session: Conversation history for this invocation's session.
        request_id: Unique id of this invocation, for logs and tracing.
        app_name: Name of the runtime that received the invocation.
        metadata: Free-form request metadata. Over HTTP this includes the
            request ``headers``; for direct ``invoke`` calls it is whatever the
            caller passed.
    """

    model: ModelProvider
    session: Session
    request_id: str
    app_name: str = "agent"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def session_id(self) -> str:
        """Shortcut for ``context.session.id``."""
        return self.session.id
