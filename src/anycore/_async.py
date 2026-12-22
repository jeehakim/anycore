"""Small asyncio helpers shared by the runtime, providers and adapters."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import inspect
import threading
from collections.abc import AsyncIterator, Coroutine, Iterable, Iterator
from typing import Any, TypeVar

T = TypeVar("T")

_DONE: Any = object()


async def iterate_in_thread(iterable: Iterable[T]) -> AsyncIterator[T]:
    """Consume a blocking iterable from async code without blocking the event loop.

    Each ``next()`` runs in a worker thread, so slow producers (a boto3 event
    stream, a sync generator handler) never stall other coroutines. Every step
    runs in the same copy of the caller's context, so context variables set by a
    generator (a tracing span, for example) are still there on its next step.
    """
    iterator: Iterator[T] = iter(iterable)
    context = contextvars.copy_context()

    def step() -> Any:
        return context.run(next, iterator, _DONE)

    try:
        while True:
            item = await asyncio.to_thread(step)
            if item is _DONE:
                return
            yield item
    finally:
        close = getattr(iterator, "close", None)
        if close is not None:
            # A cancelled consumer can leave ``next()`` still running in its worker
            # thread; closing a generator mid-step raises, and is safe to skip.
            with contextlib.suppress(ValueError, RuntimeError):
                await asyncio.to_thread(context.run, close)


async def close_stream(stream: Any) -> None:
    """Release a stream that may not have been read to the end.

    Works for async generators and SDK stream objects alike (``aclose()`` or
    ``close()``, sync or async). Without this, a consumer that stops early, such
    as an HTTP client that disconnects, leaves the upstream connection open
    until the garbage collector finds it.
    """
    close = getattr(stream, "aclose", None) or getattr(stream, "close", None)
    if close is None:
        return
    with contextlib.suppress(Exception):
        result = close()
        if inspect.isawaitable(result):
            await result


class _BackgroundLoop:
    """A lazily started event loop running on a daemon thread.

    Sync-only framework hooks (CrewAI's ``LLM.call``, LangChain's ``_generate``)
    use it to drive async providers. Running every bridged call on the *same*
    loop keeps async HTTP clients, which bind to the loop that first used them,
    working across calls.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is None or self._loop.is_closed():
                loop = asyncio.new_event_loop()
                thread = threading.Thread(
                    target=loop.run_forever, name="anycore-sync-bridge", daemon=True
                )
                thread.start()
                self._loop, self._thread = loop, thread
            return self._loop

    def run(self, coro: Coroutine[Any, Any, T]) -> T:
        loop = self._ensure_loop()
        if threading.current_thread() is self._thread:
            # Blocking the bridge loop on work scheduled onto itself would hang forever.
            coro.close()
            raise RuntimeError(
                "run_sync() was called from anycore's own bridge thread, which would deadlock. "
                "Await the coroutine instead, or move the blocking caller to a worker thread "
                "with asyncio.to_thread()."
            )
        return asyncio.run_coroutine_threadsafe(coro, loop).result()


_background_loop = _BackgroundLoop()


def run_sync(coro: Coroutine[Any, Any, T]) -> T:
    """Run ``coro`` to completion from synchronous code and return its result.

    Safe to call whether or not an event loop is already running in the current
    thread, because the coroutine executes on a dedicated background loop.

    Raises:
        RuntimeError: If called from that background loop itself (a coroutine it
            is running called back into sync code that bridges again).
    """
    return _background_loop.run(coro)
