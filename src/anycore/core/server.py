"""HTTP server mode (optional; requires ``pip install 'anycore[server]'``).

Exposes a runtime over two endpoints:

``POST /invocations``
    The request body (any JSON) is the entrypoint's payload. A regular
    entrypoint answers with ``application/json``; a streaming entrypoint answers
    with Server-Sent Events, one ``data: <json>`` line per chunk.

``GET /ping``
    Health check; returns ``{"status": "Healthy", "name": "<runtime name>"}``.

The session id is read from the ``X-Session-Id`` header (or a ``session_id``
field in a JSON object body) and echoed back in the response headers, so a
client can continue the conversation.

The paths, port (8080) and ping body follow the same HTTP contract that Amazon
Bedrock AgentCore Runtime expects from an agent container, so the same image
also runs on Cloud Run, Azure Container Apps, ECS, Kubernetes or a laptop.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import AsyncIterator, Mapping
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, Response, StreamingResponse

from anycore._async import close_stream
from anycore.core.errors import (
    AnyCoreError,
    ProviderError,
    ProviderUnavailableError,
    RateLimitError,
)

if TYPE_CHECKING:
    from anycore.core.runtime import AnyCore

__all__ = ["create_app"]

logger = logging.getLogger("anycore.server")

SESSION_HEADER = "X-Session-Id"
_SESSION_HEADERS = (SESSION_HEADER, "X-Amzn-Bedrock-AgentCore-Runtime-Session-Id")
_REQUEST_ID_HEADER = "X-Request-Id"

# Session ids are echoed in a response header, so they must be header-safe.
_VALID_SESSION_ID = re.compile(r"[\x21-\x7e]{1,256}")
_END: Any = object()


def create_app(runtime: AnyCore) -> FastAPI:
    """Build the FastAPI application serving ``runtime``."""
    api = FastAPI(
        title=runtime.name,
        description="Agent served by anycore.",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @api.get("/ping")
    async def ping() -> dict[str, str]:
        return {"status": "Healthy", "name": runtime.name}

    @api.post("/invocations")
    async def invocations(request: Request) -> Response:
        try:
            payload = await _read_payload(request)
        except ValueError as exc:
            return _error_response(400, "InvalidPayload", str(exc))
        session_id = _session_id(request, payload)
        if session_id is not None and not _VALID_SESSION_ID.fullmatch(session_id):
            return _error_response(
                400,
                "InvalidSessionId",
                "The session id must be 1-256 printable ASCII characters without spaces.",
            )

        context = runtime.new_context(
            session_id=session_id, metadata={"headers": dict(request.headers)}
        )
        headers = {SESSION_HEADER: context.session_id, _REQUEST_ID_HEADER: context.request_id}

        try:
            result = await runtime.dispatch(payload, context)
            if isinstance(result, AsyncIterator):
                # Wait for the first chunk before committing to a 200, so a failure
                # before any output (bad credentials, throttling) keeps its status code.
                first = await anext(result, _END)
                return StreamingResponse(
                    _sse(first, result, context.request_id),
                    media_type="text/event-stream",
                    headers={**headers, "Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
                )
            return JSONResponse(jsonable_encoder(result), headers=headers)
        except Exception as exc:
            status, kind, message = _describe_error(exc, context.request_id)
            return _error_response(status, kind, message, headers)

    return api


async def _read_payload(request: Request) -> Any:
    """Parse the request body as JSON; an empty body is a ``None`` payload."""
    body = await request.body()
    if not body.strip():
        return None
    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Request body is not valid JSON: {exc.msg}") from exc


def _session_id(request: Request, payload: Any) -> str | None:
    for header in _SESSION_HEADERS:
        if value := request.headers.get(header):
            return value
    if isinstance(payload, Mapping) and isinstance(payload.get("session_id"), str):
        return payload["session_id"] or None
    return None


async def _sse(first: Any, rest: AsyncIterator[Any], request_id: str) -> AsyncIterator[str]:
    """Encode chunks as Server-Sent Events, reporting mid-stream failures as an ``error`` event."""
    try:
        if first is not _END:
            yield _sse_frame(first)
            async for chunk in rest:
                yield _sse_frame(chunk)
    except Exception as exc:
        _, kind, message = _describe_error(exc, request_id)
        error = {"error": {"type": kind, "message": message, "request_id": request_id}}
        yield f"event: error\ndata: {json.dumps(error)}\n\n"
    finally:
        await close_stream(rest)  # the client may have disconnected mid-stream


def _sse_frame(chunk: Any) -> str:
    return f"data: {json.dumps(jsonable_encoder(chunk), ensure_ascii=False)}\n\n"


def _describe_error(exc: Exception, request_id: str) -> tuple[int, str, str]:
    """Map an exception to ``(http_status, error_type, client_safe_message)``.

    Provider errors embed the cloud SDK's own message, which can name accounts,
    roles and resources, so only their type reaches the client and the detail
    goes to the log. Other anycore errors carry messages written for the caller
    and are passed through. Anything else is an unexpected bug in the agent: it
    is logged in full and reported generically.
    """
    if isinstance(exc, ProviderError):
        logger.warning("Invocation %s: the model provider call failed: %s", request_id, exc)
        message = f"The model provider call failed. See the server logs for request {request_id}."
        return _status_for(exc), type(exc).__name__, message
    if isinstance(exc, AnyCoreError):
        logger.warning("Invocation %s failed: %s", request_id, exc)
        return _status_for(exc), type(exc).__name__, str(exc)
    logger.exception("Invocation %s raised an unexpected error", request_id)
    return 500, "InternalError", "The agent raised an unexpected error. See server logs."


def _status_for(exc: AnyCoreError) -> int:
    if isinstance(exc, RateLimitError):
        return 429
    if isinstance(exc, ProviderUnavailableError):
        return 503
    if isinstance(exc, ProviderError):
        return 502  # the upstream model call failed; this server itself is fine
    return 500


def _error_response(
    status: int,
    kind: str,
    message: str,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    request_id = (headers or {}).get(_REQUEST_ID_HEADER)
    error: dict[str, Any] = {"type": kind, "message": message}
    if request_id:
        error["request_id"] = request_id
    return JSONResponse({"error": error}, status_code=status, headers=dict(headers or {}))
