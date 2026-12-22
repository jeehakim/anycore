"""The runtime: one decorator that turns a function into an invocable, streamable agent.

:class:`AnyCore` owns three things and nothing else:

1. the **entrypoint** (your agent logic, written with any framework),
2. the **model provider** (which cloud answers), and
3. the **session store** (where conversation history lives).

It deliberately has no opinion about how the agent reasons. That is what keeps
it small enough to read in one sitting.
"""

from __future__ import annotations

import asyncio
import inspect
import uuid
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass
from typing import Any, TypeVar

from anycore._async import iterate_in_thread
from anycore.core.context import Context
from anycore.core.errors import ConfigurationError, MissingDependencyError
from anycore.core.model import ModelProvider
from anycore.core.session import InMemorySessionStore, Session, SessionStore

__all__ = ["AnyCore"]

HandlerT = TypeVar("HandlerT", bound=Callable[..., Any])


@dataclass(frozen=True, slots=True)
class _Handler:
    """The registered entrypoint plus how many arguments it accepts."""

    fn: Callable[..., Any]
    arity: int


class AnyCore:
    """Lightweight, framework-agnostic agent runtime.

    Example:
        >>> app = AnyCore(model=BedrockProvider(model_id="..."))
        >>>
        >>> @app.entrypoint
        ... async def agent(payload, context):
        ...     reply = await context.model.chat(payload["prompt"])
        ...     return {"result": reply.text}
        >>>
        >>> await app.invoke({"prompt": "Hello!"})
        {'result': '...'}

    The entrypoint may take ``(payload)`` or ``(payload, context)`` and may be:

    - an ``async def`` or plain ``def`` function returning a JSON-serializable result;
    - an async or sync **generator** function, to stream chunks as they are produced.

    Sync functions and generators run in a worker thread, so blocking code never
    stalls the event loop.

    Args:
        model: The model provider exposed to the entrypoint as ``context.model``.
        name: A human-readable name, used in logs and the health endpoint.
        session_store: Where conversation history is kept. Defaults to
            :class:`~anycore.core.session.InMemorySessionStore`.
    """

    def __init__(
        self,
        model: ModelProvider,
        name: str = "agent",
        session_store: SessionStore | None = None,
    ) -> None:
        self.model = model
        self.name = name
        self.session_store: SessionStore = session_store or InMemorySessionStore()
        self._handler: _Handler | None = None

    def entrypoint(self, fn: HandlerT) -> HandlerT:
        """Register ``fn`` as the agent. Use as a decorator; returns ``fn`` unchanged."""
        self._handler = _Handler(fn=fn, arity=_positional_arity(fn))
        return fn

    async def invoke(
        self,
        payload: Any = None,
        *,
        session_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Any:
        """Run the agent once and return its final result.

        If the entrypoint streams, the chunks are collected: all-string streams
        are concatenated into one string, anything else is returned as a list.

        Args:
            payload: The request body passed to the entrypoint.
            session_id: Conversation to continue. A fresh id is generated if omitted.
            metadata: Arbitrary request metadata, exposed as ``context.metadata``.
        """
        result = await self.dispatch(payload, self.new_context(session_id, metadata))
        if isinstance(result, AsyncIterator):
            chunks = [chunk async for chunk in result]
            if chunks and all(isinstance(chunk, str) for chunk in chunks):
                return "".join(chunks)
            return chunks
        return result

    async def stream(
        self,
        payload: Any = None,
        *,
        session_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> AsyncIterator[Any]:
        """Run the agent and yield chunks as the entrypoint produces them.

        A non-streaming entrypoint yields exactly one chunk: its return value.
        Arguments are the same as :meth:`invoke`.
        """
        result = await self.dispatch(payload, self.new_context(session_id, metadata))
        if isinstance(result, AsyncIterator):
            async for chunk in result:
                yield chunk
        else:
            yield result

    def new_context(
        self,
        session_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Context:
        """Build the :class:`~anycore.core.context.Context` for one invocation."""
        return Context(
            model=self.model,
            session=Session(session_id or uuid.uuid4().hex, self.session_store),
            request_id=uuid.uuid4().hex,
            app_name=self.name,
            metadata=dict(metadata or {}),
        )

    async def dispatch(self, payload: Any, context: Context) -> Any:
        """Call the entrypoint with an explicit context.

        This is the low-level primitive behind :meth:`invoke`, :meth:`stream` and
        the HTTP server. It returns either the entrypoint's result, or an
        ``AsyncIterator`` of chunks when the entrypoint streams.

        Raises:
            ConfigurationError: If no entrypoint has been registered.
        """
        if self._handler is None:
            raise ConfigurationError(
                f"No entrypoint registered on runtime '{self.name}'. "
                "Decorate your agent function with @app.entrypoint."
            )
        fn = self._handler.fn
        args = (payload, context)[: self._handler.arity]

        if inspect.isasyncgenfunction(fn):
            return fn(*args)
        if inspect.isgeneratorfunction(fn):
            return iterate_in_thread(fn(*args))

        if inspect.iscoroutinefunction(fn):
            result = await fn(*args)
        else:
            result = await asyncio.to_thread(fn, *args)
            if inspect.isawaitable(result):
                result = await result

        # A regular function may also hand back a stream it got from a framework.
        if hasattr(result, "__aiter__"):
            return aiter(result)
        if inspect.isgenerator(result):
            return iterate_in_thread(result)
        return result

    def asgi(self) -> Any:
        """Return a FastAPI application exposing this runtime over HTTP.

        Use it to mount the runtime in an existing ASGI stack or to run it with
        any ASGI server (``uvicorn my_agent:api``). See :mod:`anycore.core.server`
        for the endpoints. Requires ``pip install 'anycore[server]'``.
        """
        try:
            from anycore.core.server import create_app
        except ImportError as exc:
            raise MissingDependencyError("fastapi", "server") from exc
        return create_app(self)

    def run(self, host: str = "127.0.0.1", port: int = 8080, **uvicorn_options: Any) -> None:
        """Serve the runtime over HTTP until interrupted.

        Binds to localhost by default; pass ``host="0.0.0.0"`` inside a container.
        Requires ``pip install 'anycore[server]'``.

        Args:
            host: Interface to bind.
            port: TCP port to listen on.
            **uvicorn_options: Extra keyword arguments for ``uvicorn.run``.
        """
        api = self.asgi()
        try:
            import uvicorn
        except ImportError as exc:
            raise MissingDependencyError("uvicorn", "server") from exc
        uvicorn.run(api, host=host, port=port, **uvicorn_options)

    def __repr__(self) -> str:
        return f"AnyCore(name={self.name!r}, model={type(self.model).__name__})"


def _positional_arity(fn: Callable[..., Any]) -> int:
    """Return how many of ``(payload, context)`` the handler accepts: 1 or 2."""
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"Cannot inspect entrypoint {fn!r}: {exc}") from exc

    if any(p.kind is p.VAR_POSITIONAL for p in params):
        return 2
    positional = [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    required = [p for p in positional if p.default is p.empty]
    if not positional or len(required) > 2:
        name = getattr(fn, "__name__", repr(fn))
        raise ConfigurationError(
            f"Entrypoint '{name}' must accept (payload) or (payload, context); "
            f"got signature {inspect.signature(fn)}."
        )
    return min(len(positional), 2)
