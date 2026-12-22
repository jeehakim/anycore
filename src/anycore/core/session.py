"""Conversation session storage.

:class:`SessionStore` is a three-method async protocol. The runtime ships an
in-memory implementation; plug in Redis, DynamoDB, Firestore, Postgres or
anything else by implementing the same three methods. Messages serialize with
``Message.to_dict()`` and load with ``Message.from_dict()``, so a durable store
is usually ~30 lines (see ``examples/06_sqlite_session_store.py``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from anycore.core.types import Message, MessageLike, coerce_messages

__all__ = ["InMemorySessionStore", "Session", "SessionStore"]


@runtime_checkable
class SessionStore(Protocol):
    """Persistence interface for conversation history, keyed by session id."""

    async def get(self, session_id: str) -> list[Message]:
        """Return the messages stored for ``session_id`` (empty if unknown), oldest first."""
        ...

    async def append(self, session_id: str, messages: Sequence[Message]) -> None:
        """Append ``messages`` to the session, creating it if needed."""
        ...

    async def clear(self, session_id: str) -> None:
        """Delete all messages of the session. A no-op if it does not exist."""
        ...


class InMemorySessionStore:
    """Process-local session store.

    Suitable for development, tests and single-process deployments. History is
    lost on restart and not shared between workers; use a durable
    :class:`SessionStore` for anything else.
    """

    def __init__(self) -> None:
        self._sessions: dict[str, list[Message]] = {}

    async def get(self, session_id: str) -> list[Message]:
        return list(self._sessions.get(session_id, ()))

    async def append(self, session_id: str, messages: Sequence[Message]) -> None:
        self._sessions.setdefault(session_id, []).extend(messages)

    async def clear(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)


class Session:
    """A handle on one conversation, bound to a :class:`SessionStore`.

    The runtime creates one per invocation and exposes it as ``context.session``
    so handlers never deal with session ids or stores directly.
    """

    __slots__ = ("_store", "id")

    def __init__(self, session_id: str, store: SessionStore) -> None:
        self.id = session_id
        self._store = store

    async def history(self) -> list[Message]:
        """Return the messages recorded so far, oldest first."""
        return await self._store.get(self.id)

    async def add(self, *messages: MessageLike) -> None:
        """Record one or more messages (``Message`` objects or role/content dicts)."""
        await self._store.append(self.id, coerce_messages(messages))

    async def clear(self) -> None:
        """Forget the conversation."""
        await self._store.clear(self.id)

    def __repr__(self) -> str:
        return f"Session(id={self.id!r})"
