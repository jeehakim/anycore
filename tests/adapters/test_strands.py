"""Tests for the Strands Agents adapter, run against the real library."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("strands")

from pydantic import BaseModel
from strands import Agent
from strands import tool as strands_tool
from strands.types.exceptions import ModelThrottledException

from anycore import AnyCore, Context, Message, RateLimitError, ToolCall
from anycore.adapters.strands import AnyCoreModel
from anycore.testing import FakeProvider


@strands_tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


def make_agent(provider: FakeProvider, **kwargs: Any) -> Agent:
    return Agent(model=AnyCoreModel(provider), callback_handler=None, **kwargs)


async def collect(model: AnyCoreModel, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
    return [event async for event in model.stream(*args, **kwargs)]


async def test_stream_emits_converse_style_events_for_text() -> None:
    model = AnyCoreModel(FakeProvider(["Hello there"]))
    events = await collect(model, [{"role": "user", "content": [{"text": "Hi"}]}])

    assert [next(iter(e)) for e in events] == [
        "messageStart",
        "contentBlockStart",
        "contentBlockDelta",
        "contentBlockDelta",
        "contentBlockStop",
        "messageStop",
        "metadata",
    ]
    assert events[-2] == {"messageStop": {"stopReason": "end_turn"}}
    assert events[-1]["metadata"]["usage"]["totalTokens"] > 0


async def test_stream_emits_tool_use_blocks() -> None:
    reply = Message.assistant(
        "Checking.", [ToolCall("t1", "multiply", {"a": 6, "b": 7}, {"thought_signature": "sig"})]
    )
    events = await collect(AnyCoreModel(FakeProvider([reply])), "6 x 7?")

    starts = [e["contentBlockStart"]["start"] for e in events if "contentBlockStart" in e]
    assert starts == [
        {},
        {"toolUse": {"toolUseId": "t1", "name": "multiply", "reasoningSignature": "sig"}},
    ]
    tool_delta = next(
        e["contentBlockDelta"]["delta"]["toolUse"]
        for e in events
        if "toolUse" in e.get("contentBlockDelta", {}).get("delta", {})
    )
    assert tool_delta == {"input": '{"a": 6, "b": 7}'}
    assert {"messageStop": {"stopReason": "tool_use"}} in events


async def test_messages_tools_system_and_options_reach_the_provider() -> None:
    provider = FakeProvider()
    model = AnyCoreModel(provider, temperature=0.2)
    model.update_config(max_tokens=128, model_id="ignored-by-the-provider")
    messages = [
        {"role": "user", "content": [{"text": "6 x 7?"}]},
        {
            "role": "assistant",
            "content": [
                {"text": "Checking."},
                {"toolUse": {"toolUseId": "t1", "name": "multiply", "input": {"a": 6, "b": 7}}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"toolResult": {"toolUseId": "t1", "status": "success", "content": [{"json": 42}]}}
            ],
        },
    ]
    tool_specs = [
        {
            "name": "multiply",
            "description": "Multiply.",
            "inputSchema": {"json": {"type": "object", "properties": {"a": {"type": "integer"}}}},
        }
    ]
    await collect(model, messages, tool_specs, "Be exact.")

    call = provider.calls[0]
    assert call.messages == [
        Message.user("6 x 7?"),
        Message.assistant("Checking.", [ToolCall("t1", "multiply", {"a": 6, "b": 7})]),
        Message.tool("42", tool_call_id="t1", name="multiply"),
    ]
    assert call.tools[0].name == "multiply"
    assert call.tools[0].parameters["properties"] == {"a": {"type": "integer"}}
    assert call.options == {"system": "Be exact.", "temperature": 0.2, "max_tokens": 128}
    assert model.get_config()["max_tokens"] == 128


async def test_rate_limits_become_strands_throttling_errors() -> None:
    model = AnyCoreModel(FakeProvider([RateLimitError("slow down", provider="fake")]))
    with pytest.raises(ModelThrottledException):
        await collect(model, "Hi")


async def test_real_agent_answers() -> None:
    result = await make_agent(FakeProvider(["Hello from Strands!"])).invoke_async("Hi")
    assert str(result).strip() == "Hello from Strands!"


async def test_real_agent_runs_a_tool_loop() -> None:
    provider = FakeProvider([FakeProvider.tool_call("multiply", {"a": 6, "b": 7}), "It is 42."])
    agent = make_agent(provider, tools=[multiply], system_prompt="Be exact.")
    result = await agent.invoke_async("6 x 7?")

    assert str(result).strip() == "It is 42."
    assert len(provider.calls) == 2
    assert provider.calls[0].options["system"] == "Be exact."
    assert [t.name for t in provider.calls[0].tools] == ["multiply"]
    assert provider.calls[1].messages[-1] == Message.tool(
        "42", tool_call_id="call_multiply", name="multiply"
    )


async def test_structured_output() -> None:
    class Weather(BaseModel):
        """A weather report."""

        city: str
        celsius: float

    provider = FakeProvider([FakeProvider.tool_call("Weather", {"city": "Seoul", "celsius": 21.5})])
    model = AnyCoreModel(provider)
    events = [e async for e in model.structured_output(Weather, "Weather in Seoul?")]

    assert events[-1]["output"] == Weather(city="Seoul", celsius=21.5)
    assert provider.calls[0].tools[0].name == "Weather"


async def test_agent_inside_an_entrypoint() -> None:
    app = AnyCore(model=FakeProvider(["Hello from the runtime!"]))

    @app.entrypoint
    async def handler(payload: dict[str, str], context: Context) -> dict[str, str]:
        agent = Agent(model=AnyCoreModel(context.model), callback_handler=None)
        return {"result": str(await agent.invoke_async(payload["prompt"])).strip()}

    assert await app.invoke({"prompt": "Hi"}) == {"result": "Hello from the runtime!"}
