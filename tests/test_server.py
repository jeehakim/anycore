"""Tests for the optional FastAPI server mode."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import pytest

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from anycore import AnyCore, AuthenticationError, Context, Message, RateLimitError
from anycore.testing import FakeProvider


def client_for(app: AnyCore) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app.asgi())
    return httpx.AsyncClient(transport=transport, base_url="http://test")


def parse_sse(body: str) -> list[tuple[str, Any]]:
    """Parse an SSE body into (event, data) pairs."""
    events = []
    for block in body.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((fields.get("event", "message"), json.loads(fields["data"])))
    return events


async def test_ping(app: AnyCore) -> None:
    async with client_for(app) as client:
        response = await client.get("/ping")
    assert response.status_code == 200
    assert response.json() == {"status": "Healthy", "name": "test-agent"}


async def test_invocation_returns_json_and_session_headers(app: AnyCore) -> None:
    @app.entrypoint
    async def handler(payload: dict[str, str], context: Context) -> dict[str, str]:
        reply = await context.model.chat(payload["prompt"])
        return {"result": reply.text, "session": context.session_id}

    async with client_for(app) as client:
        response = await client.post(
            "/invocations", json={"prompt": "hi"}, headers={"X-Session-Id": "abc"}
        )

    assert response.status_code == 200
    assert response.json() == {"result": "echo: hi", "session": "abc"}
    assert response.headers["x-session-id"] == "abc"
    assert response.headers["x-request-id"]


@pytest.mark.parametrize(
    ("headers", "body", "expected"),
    [
        ({"X-Amzn-Bedrock-AgentCore-Runtime-Session-Id": "from-agentcore"}, {}, "from-agentcore"),
        ({}, {"session_id": "from-body"}, "from-body"),
        ({"X-Session-Id": "header-wins"}, {"session_id": "from-body"}, "header-wins"),
    ],
)
async def test_session_id_sources(
    app: AnyCore, headers: dict[str, str], body: dict[str, str], expected: str
) -> None:
    @app.entrypoint
    async def handler(payload: Any, context: Context) -> str:
        return context.session_id

    async with client_for(app) as client:
        response = await client.post("/invocations", json=body, headers=headers)
    assert response.json() == expected


async def test_session_persists_between_http_calls() -> None:
    app = AnyCore(model=FakeProvider())

    @app.entrypoint
    async def handler(payload: dict[str, str], context: Context) -> int:
        await context.session.add(Message.user(payload["prompt"]))
        return len(await context.session.history())

    async with client_for(app) as client:
        first = await client.post("/invocations", json={"prompt": "a"})
        session_id = first.headers["x-session-id"]
        second = await client.post(
            "/invocations", json={"prompt": "b"}, headers={"X-Session-Id": session_id}
        )
    assert (first.json(), second.json()) == (1, 2)


async def test_request_headers_are_exposed_as_metadata(app: AnyCore) -> None:
    @app.entrypoint
    async def handler(payload: Any, context: Context) -> str:
        return context.metadata["headers"]["x-tenant"]

    async with client_for(app) as client:
        response = await client.post("/invocations", json={}, headers={"X-Tenant": "acme"})
    assert response.json() == "acme"


async def test_streaming_entrypoint_responds_with_sse(app: AnyCore) -> None:
    @app.entrypoint
    async def handler(payload: dict[str, str], context: Context) -> AsyncIterator[Any]:
        async for event in context.model.stream(payload["prompt"]):
            if event.type == "text":
                yield event.text
        yield {"done": True}

    async with client_for(app) as client:
        response = await client.post("/invocations", json={"prompt": "hi there"})

    assert response.headers["content-type"].startswith("text/event-stream")
    assert parse_sse(response.text) == [
        ("message", "echo: "),
        ("message", "hi "),
        ("message", "there"),
        ("message", {"done": True}),
    ]


async def test_error_in_the_middle_of_a_stream_becomes_an_error_event(app: AnyCore) -> None:
    @app.entrypoint
    async def handler(payload: Any) -> AsyncIterator[str]:
        yield "partial"
        raise RateLimitError("slow down", provider="fake")

    async with client_for(app) as client:
        response = await client.post("/invocations", json={})

    events = parse_sse(response.text)
    assert events[0] == ("message", "partial")
    assert events[1][0] == "error"
    assert events[1][1]["error"]["type"] == "RateLimitError"


async def test_invalid_json_is_a_400(app: AnyCore) -> None:
    @app.entrypoint
    async def handler(payload: Any) -> Any:
        return payload

    async with client_for(app) as client:
        response = await client.post("/invocations", content=b"{not json")
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "InvalidPayload"


async def test_empty_body_is_a_none_payload(app: AnyCore) -> None:
    @app.entrypoint
    async def handler(payload: Any) -> dict[str, bool]:
        return {"payload_is_none": payload is None}

    async with client_for(app) as client:
        response = await client.post("/invocations")
    assert response.json() == {"payload_is_none": True}


async def test_provider_errors_map_to_http_statuses(app: AnyCore) -> None:
    @app.entrypoint
    async def handler(payload: Any) -> None:
        raise RateLimitError("slow down", provider="fake", status_code=429)

    async with client_for(app) as client:
        response = await client.post("/invocations", json={})
    assert response.status_code == 429
    error = response.json()["error"]
    assert error["type"] == "RateLimitError"
    assert error["request_id"] == response.headers["x-request-id"]
    assert error["request_id"] in error["message"]


async def test_provider_error_details_stay_in_the_server_log(
    app: AnyCore, caplog: pytest.LogCaptureFixture
) -> None:
    """Cloud SDK messages can name accounts and roles; callers only get the error type."""
    detail = "User arn:aws:iam::123456789012:role/agent is not authorized"

    @app.entrypoint
    async def handler(payload: Any) -> None:
        raise AuthenticationError(detail, provider="bedrock", status_code=403)

    async with client_for(app) as client:
        response = await client.post("/invocations", json={})
    assert response.status_code == 502
    assert response.json()["error"]["type"] == "AuthenticationError"
    assert "123456789012" not in response.text
    assert detail in caplog.text


async def test_stream_that_fails_before_its_first_chunk_keeps_its_status(app: AnyCore) -> None:
    @app.entrypoint
    async def handler(payload: Any) -> AsyncIterator[str]:
        raise RateLimitError("slow down", provider="fake")
        yield "never"

    async with client_for(app) as client:
        response = await client.post("/invocations", json={})
    assert response.status_code == 429
    assert response.headers["content-type"] == "application/json"
    assert response.json()["error"]["type"] == "RateLimitError"


async def test_stream_that_yields_nothing_is_an_empty_event_stream(app: AnyCore) -> None:
    @app.entrypoint
    async def handler(payload: Any) -> AsyncIterator[str]:
        return
        yield "never"

    async with client_for(app) as client:
        response = await client.post("/invocations", json={})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text == ""


@pytest.mark.parametrize("session_id", ["세션-1", "two words", "a\r\nX-Injected: 1", "x" * 257])
async def test_session_ids_that_cannot_be_a_header_are_rejected_before_the_handler_runs(
    app: AnyCore, session_id: str
) -> None:
    calls = []

    @app.entrypoint
    async def handler(payload: Any) -> str:
        calls.append(payload)
        return "ok"

    async with client_for(app) as client:
        response = await client.post("/invocations", json={"session_id": session_id})
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "InvalidSessionId"
    assert calls == []


@pytest.mark.parametrize("result", [float("nan"), object()])
async def test_results_that_cannot_be_serialized_are_a_json_500(app: AnyCore, result: Any) -> None:
    @app.entrypoint
    async def handler(payload: Any) -> Any:
        return result

    async with client_for(app) as client:
        response = await client.post("/invocations", json={})
    assert response.status_code == 500
    assert response.json()["error"]["type"] == "InternalError"
    assert "x-request-id" in response.headers


async def test_api_schema_is_not_served(app: AnyCore) -> None:
    async with client_for(app) as client:
        assert (await client.get("/openapi.json")).status_code == 404
        assert (await client.get("/docs")).status_code == 404


async def test_unexpected_errors_do_not_leak_details(app: AnyCore) -> None:
    @app.entrypoint
    async def handler(payload: Any) -> None:
        raise RuntimeError("secret database password")

    async with client_for(app) as client:
        response = await client.post("/invocations", json={})
    assert response.status_code == 500
    assert response.json()["error"]["type"] == "InternalError"
    assert "secret" not in response.text


async def test_missing_entrypoint_is_reported(app: AnyCore) -> None:
    async with client_for(app) as client:
        response = await client.post("/invocations", json={})
    assert response.status_code == 500
    assert response.json()["error"]["type"] == "ConfigurationError"
