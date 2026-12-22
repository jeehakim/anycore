"""Tests for the runtime entrypoint, context passing, streaming and sessions."""

from __future__ import annotations

import asyncio
import contextvars
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest

from anycore import AnyCore, ConfigurationError, Context, InMemorySessionStore, Message
from anycore._async import run_sync
from anycore.testing import FakeProvider


async def test_invoke_requires_an_entrypoint(app: AnyCore) -> None:
    with pytest.raises(ConfigurationError, match="No entrypoint registered"):
        await app.invoke({"prompt": "hi"})


async def test_entrypoint_returns_the_function_unchanged(app: AnyCore) -> None:
    async def handler(payload: Any) -> Any:
        return payload

    assert app.entrypoint(handler) is handler


async def test_async_entrypoint_receives_payload_and_context(
    app: AnyCore, provider: FakeProvider
) -> None:
    seen: dict[str, Any] = {}

    @app.entrypoint
    async def handler(payload: dict[str, str], context: Context) -> dict[str, str]:
        seen["context"] = context
        reply = await context.model.chat(payload["prompt"])
        return {"result": reply.text}

    result = await app.invoke({"prompt": "hello"}, session_id="s1", metadata={"user": "ada"})

    assert result == {"result": "echo: hello"}
    context = seen["context"]
    assert context.model is provider
    assert context.session_id == "s1"
    assert context.app_name == "test-agent"
    assert context.metadata == {"user": "ada"}
    assert context.request_id


async def test_entrypoint_may_take_only_the_payload(app: AnyCore) -> None:
    @app.entrypoint
    async def handler(payload: str) -> str:
        return payload.upper()

    assert await app.invoke("hi") == "HI"


async def test_sync_entrypoint_runs_without_blocking(app: AnyCore) -> None:
    @app.entrypoint
    def handler(payload: dict[str, int]) -> int:
        return payload["a"] + payload["b"]

    assert await app.invoke({"a": 2, "b": 3}) == 5


@pytest.mark.parametrize("signature", ["none", "three"])
def test_invalid_entrypoint_signature_is_rejected(app: AnyCore, signature: str) -> None:
    def no_args() -> None: ...

    def three_args(a: Any, b: Any, c: Any) -> None: ...

    with pytest.raises(ConfigurationError, match=r"\(payload\) or \(payload, context\)"):
        app.entrypoint(no_args if signature == "none" else three_args)


async def test_each_invocation_gets_a_fresh_session_and_request_id(app: AnyCore) -> None:
    @app.entrypoint
    async def handler(payload: Any, context: Context) -> tuple[str, str]:
        return context.session_id, context.request_id

    first, second = await app.invoke(), await app.invoke()
    assert first[0] != second[0]
    assert first[1] != second[1]


async def test_session_history_persists_across_invocations() -> None:
    store = InMemorySessionStore()
    app = AnyCore(model=FakeProvider(["Hi Ada!", "Your name is Ada."]), session_store=store)

    @app.entrypoint
    async def handler(payload: dict[str, str], context: Context) -> str:
        history = await context.session.history()
        user = Message.user(payload["prompt"])
        reply = await context.model.chat([*history, user])
        await context.session.add(user, reply.message)
        return reply.text

    assert await app.invoke({"prompt": "I'm Ada"}, session_id="chat") == "Hi Ada!"
    assert await app.invoke({"prompt": "Who am I?"}, session_id="chat") == "Your name is Ada."

    second_call = app.model.calls[1]  # type: ignore[attr-defined]
    assert [m.content for m in second_call.messages] == ["I'm Ada", "Hi Ada!", "Who am I?"]
    assert len(await store.get("chat")) == 4
    assert await store.get("another-session") == []


async def test_async_generator_entrypoint_streams(app: AnyCore) -> None:
    @app.entrypoint
    async def handler(payload: str, context: Context) -> AsyncIterator[str]:
        async for event in context.model.stream(payload):
            if event.type == "text":
                yield event.text

    chunks = [chunk async for chunk in app.stream("one two")]
    assert chunks == ["echo: ", "one ", "two"]
    # invoke() on a streaming entrypoint joins string chunks.
    assert await app.invoke("one two") == "echo: one two"


async def test_sync_generator_entrypoint_streams(app: AnyCore) -> None:
    @app.entrypoint
    def handler(payload: int) -> Iterator[dict[str, int]]:
        for index in range(payload):
            yield {"step": index}

    assert [chunk async for chunk in app.stream(3)] == [{"step": 0}, {"step": 1}, {"step": 2}]
    # Non-string chunks are returned as a list.
    assert await app.invoke(2) == [{"step": 0}, {"step": 1}]


async def test_stream_of_a_non_streaming_entrypoint_yields_once(app: AnyCore) -> None:
    @app.entrypoint
    async def handler(payload: str) -> dict[str, str]:
        return {"result": payload}

    assert [chunk async for chunk in app.stream("x")] == [{"result": "x"}]


async def test_entrypoint_may_return_a_stream_from_a_regular_function(app: AnyCore) -> None:
    async def numbers() -> AsyncIterator[int]:
        for index in range(3):
            yield index

    @app.entrypoint
    async def handler(payload: Any) -> AsyncIterator[int]:
        return numbers()

    assert [chunk async for chunk in app.stream()] == [0, 1, 2]


async def test_handler_exceptions_propagate_unchanged(app: AnyCore) -> None:
    @app.entrypoint
    async def handler(payload: Any) -> None:
        raise KeyError("boom")

    with pytest.raises(KeyError, match="boom"):
        await app.invoke({})


async def test_model_can_be_swapped_with_one_assignment(app: AnyCore) -> None:
    @app.entrypoint
    async def handler(payload: str, context: Context) -> str:
        return (await context.model.chat(payload)).text

    assert await app.invoke("hi") == "echo: hi"
    app.model = FakeProvider(["from another cloud"])
    assert await app.invoke("hi") == "from another cloud"


async def test_sync_generator_keeps_its_context_variables_between_steps(app: AnyCore) -> None:
    marker: contextvars.ContextVar[str] = contextvars.ContextVar("marker", default="unset")

    @app.entrypoint
    def handler(payload: Any) -> Iterator[str]:
        marker.set("set by the first step")
        yield "first"
        yield marker.get()

    assert [chunk async for chunk in app.stream({})] == ["first", "set by the first step"]


async def test_run_sync_refuses_to_deadlock_its_own_loop() -> None:
    async def reenter() -> None:
        run_sync(asyncio.sleep(0))

    with pytest.raises(RuntimeError, match="would deadlock"):
        await asyncio.to_thread(run_sync, reenter())
