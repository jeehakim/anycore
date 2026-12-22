"""Tests for the reference ReAct agent."""

from __future__ import annotations

import asyncio

import pytest

from anycore import AnyCore, Context, Message, ToolCall, tool
from anycore.adapters.react import ReActAgent
from anycore.testing import FakeProvider


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@tool
async def lookup(key: str) -> dict[str, str]:
    """Look up a record."""
    await asyncio.sleep(0)
    return {"key": key, "value": "found"}


@tool
def explode() -> str:
    """Always fails."""
    raise RuntimeError("kaboom")


async def test_answers_directly_when_no_tool_is_needed() -> None:
    result = await ReActAgent(FakeProvider(["Just text."]), tools=[add]).run("Hi")

    assert result.text == "Just text."
    assert result.steps == 1
    assert [m.role for m in result.new_messages] == ["user", "assistant"]


async def test_runs_tools_and_feeds_results_back() -> None:
    provider = FakeProvider([FakeProvider.tool_call("add", {"a": 19, "b": 23}), "It is 42."])
    result = await ReActAgent(provider, tools=[add], system="Be exact.").run("19 + 23?")

    assert result.text == "It is 42."
    assert result.steps == 2
    assert [m.role for m in result.new_messages] == ["user", "assistant", "tool", "assistant"]
    assert result.new_messages[2] == Message.tool("42", tool_call_id="call_add", name="add")

    # The second model call saw the tool result, the tools, and the system prompt.
    second = provider.calls[1]
    assert second.messages[-1].content == "42"
    assert [t.name for t in second.tools] == ["add"]
    assert second.options["system"] == "Be exact."


async def test_parallel_tool_calls_keep_their_order() -> None:
    calls = [ToolCall("c1", "add", {"a": 1, "b": 1}), ToolCall("c2", "lookup", {"key": "k"})]
    provider = FakeProvider([Message.assistant(tool_calls=calls), "Done."])
    result = await ReActAgent(provider, tools=[add, lookup]).run("Go")

    tool_messages = [m for m in result.new_messages if m.role == "tool"]
    assert [m.tool_call_id for m in tool_messages] == ["c1", "c2"]
    assert tool_messages[0].content == "2"
    assert tool_messages[1].content == '{"key": "k", "value": "found"}'


async def test_tool_errors_are_reported_to_the_model_not_raised() -> None:
    provider = FakeProvider(
        [
            FakeProvider.tool_call("explode"),
            FakeProvider.tool_call("missing_tool"),
            "Recovered.",
        ]
    )
    result = await ReActAgent(provider, tools=[explode]).run("Go")

    tool_messages = [m.content for m in result.new_messages if m.role == "tool"]
    assert tool_messages[0] == "Error: RuntimeError: kaboom"
    assert "unknown tool 'missing_tool'" in tool_messages[1]
    assert result.text == "Recovered."


async def test_max_steps_stops_a_runaway_loop() -> None:
    provider = FakeProvider([FakeProvider.tool_call("add", {"a": 1, "b": 1})])  # repeats forever
    result = await ReActAgent(provider, tools=[add], max_steps=3).run("Loop")

    assert result.steps == 3
    assert result.stop_reason == "other"
    assert len(provider.calls) == 3


def test_max_steps_must_be_positive() -> None:
    with pytest.raises(ValueError, match="max_steps"):
        ReActAgent(FakeProvider(), max_steps=0)


async def test_history_is_sent_but_not_returned_as_new() -> None:
    provider = FakeProvider(["Your name is Ada."])
    history = [Message.user("I'm Ada"), Message.assistant("Hi Ada!")]
    result = await ReActAgent(provider).run("Who am I?", history=history)

    assert [m.content for m in provider.calls[0].messages] == ["I'm Ada", "Hi Ada!", "Who am I?"]
    assert [m.content for m in result.new_messages] == ["Who am I?", "Your name is Ada."]


async def test_usage_is_summed_and_options_are_forwarded() -> None:
    provider = FakeProvider([FakeProvider.tool_call("add", {"a": 1, "b": 2}), "three"])
    result = await ReActAgent(provider, tools=[add], temperature=0.0).run("one plus two")

    assert result.usage.total_tokens > 0
    assert all(call.options["temperature"] == 0.0 for call in provider.calls)


async def test_stream_emits_text_and_tool_activity() -> None:
    provider = FakeProvider([FakeProvider.tool_call("add", {"a": 2, "b": 2}), "It is four."])
    events = [event async for event in ReActAgent(provider, tools=[add]).stream("2 + 2?")]

    assert [event.type for event in events] == [
        "tool_call",
        "tool_result",
        "text",
        "text",
        "text",
        "done",
    ]
    assert events[1].text == "4"
    assert "".join(e.text for e in events if e.type == "text") == "It is four."
    assert events[-1].result is not None
    assert events[-1].result.text == "It is four."


async def test_inside_an_entrypoint_with_session_memory() -> None:
    app = AnyCore(model=FakeProvider([FakeProvider.tool_call("add", {"a": 1, "b": 1}), "Two."]))

    @app.entrypoint
    async def handler(payload: dict[str, str], context: Context) -> str:
        agent = ReActAgent(context.model, tools=[add])
        result = await agent.run(payload["prompt"], history=await context.session.history())
        await context.session.add(*result.new_messages)
        return result.text

    assert await app.invoke({"prompt": "1 + 1?"}, session_id="s") == "Two."
    assert [m.role for m in await app.session_store.get("s")] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
