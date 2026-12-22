"""Tests for session storage."""

from __future__ import annotations

from anycore import InMemorySessionStore, Message, Session, SessionStore


async def test_in_memory_store_implements_the_protocol() -> None:
    assert isinstance(InMemorySessionStore(), SessionStore)


async def test_sessions_are_isolated_and_ordered() -> None:
    store = InMemorySessionStore()
    await store.append("a", [Message.user("1"), Message.assistant("2")])
    await store.append("a", [Message.user("3")])
    await store.append("b", [Message.user("other")])

    assert [m.content for m in await store.get("a")] == ["1", "2", "3"]
    assert [m.content for m in await store.get("b")] == ["other"]
    assert await store.get("missing") == []


async def test_get_returns_a_copy() -> None:
    store = InMemorySessionStore()
    await store.append("a", [Message.user("1")])
    (await store.get("a")).append(Message.user("mutation"))
    assert len(await store.get("a")) == 1


async def test_clear_is_idempotent() -> None:
    store = InMemorySessionStore()
    await store.append("a", [Message.user("1")])
    await store.clear("a")
    await store.clear("a")
    assert await store.get("a") == []


async def test_session_handle_accepts_messages_and_dicts() -> None:
    session = Session("s1", InMemorySessionStore())
    await session.add(Message.user("hi"), {"role": "assistant", "content": "hello"})
    assert await session.history() == [Message.user("hi"), Message.assistant("hello")]
    await session.clear()
    assert await session.history() == []


async def test_custom_store_plugs_in() -> None:
    """Any object with the three async methods works; no base class needed."""

    class RecordingStore:
        def __init__(self) -> None:
            self.data: dict[str, list[dict[str, object]]] = {}

        async def get(self, session_id: str) -> list[Message]:
            return [Message.from_dict(row) for row in self.data.get(session_id, [])]

        async def append(self, session_id: str, messages: list[Message]) -> None:
            self.data.setdefault(session_id, []).extend(m.to_dict() for m in messages)

        async def clear(self, session_id: str) -> None:
            self.data.pop(session_id, None)

    store = RecordingStore()
    assert isinstance(store, SessionStore)
    session = Session("s1", store)
    await session.add(Message.user("persist me"))
    assert store.data == {"s1": [{"role": "user", "content": "persist me"}]}
    assert await session.history() == [Message.user("persist me")]
