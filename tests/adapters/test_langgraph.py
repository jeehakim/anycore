"""Tests for the LangGraph / LangChain adapter, run against the real libraries."""

from __future__ import annotations

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("langchain_core")

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool as langchain_tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from anycore import AnyCore, Context, Message, ToolCall
from anycore.adapters.langgraph import (
    AnyCoreChatModel,
    from_langchain_messages,
    to_langchain_messages,
)
from anycore.testing import FakeProvider


@langchain_tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


def build_graph(provider: FakeProvider):  # type: ignore[no-untyped-def]
    """A standard LangGraph tool-calling loop: model -> tools -> model."""
    model = AnyCoreChatModel(provider=provider).bind_tools([multiply])

    async def call_model(state: MessagesState) -> dict[str, list[AIMessage]]:
        return {"messages": [await model.ainvoke(state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    graph.add_node("tools", ToolNode([multiply]))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)
    graph.add_edge("tools", "model")
    return graph.compile()


async def test_ainvoke_returns_an_ai_message_with_metadata() -> None:
    model = AnyCoreChatModel(provider=FakeProvider(["Hello!"]), model_options={"temperature": 0})
    message = await model.ainvoke([SystemMessage("Be nice."), HumanMessage("Hi")])

    assert isinstance(message, AIMessage)
    assert message.content == "Hello!"
    assert message.response_metadata["stop_reason"] == "end_turn"
    assert message.usage_metadata is not None
    assert message.usage_metadata["total_tokens"] > 0

    call = model.provider.calls[0]
    assert [m.role for m in call.messages] == ["system", "user"]
    assert call.options["temperature"] == 0


def test_sync_invoke_works() -> None:
    model = AnyCoreChatModel(provider=FakeProvider(["Hello from sync!"]))
    assert model.invoke("Hi").content == "Hello from sync!"


async def test_sync_invoke_works_inside_a_running_event_loop() -> None:
    model = AnyCoreChatModel(provider=FakeProvider(["Still works."]))
    assert model.invoke("Hi").content == "Still works."


async def test_astream_yields_token_chunks() -> None:
    model = AnyCoreChatModel(provider=FakeProvider(["one two three"]))
    chunks = [chunk async for chunk in model.astream("Count")]

    assert [c.content for c in chunks if c.content] == ["one ", "two ", "three"]
    merged = chunks[0]
    for chunk in chunks[1:]:
        merged += chunk
    assert merged.content == "one two three"
    assert merged.usage_metadata is not None


async def test_bind_tools_sends_schemas_and_returns_tool_calls() -> None:
    provider = FakeProvider([FakeProvider.tool_call("multiply", {"a": 6, "b": 7})])
    model = AnyCoreChatModel(provider=provider).bind_tools([multiply])
    message = await model.ainvoke("6 x 7?")

    assert message.tool_calls == [
        {"name": "multiply", "args": {"a": 6, "b": 7}, "id": "call_multiply", "type": "tool_call"}
    ]
    (sent,) = provider.calls[0].tools
    assert sent.name == "multiply"
    assert sent.description == "Multiply two integers."
    assert set(sent.parameters["properties"]) == {"a", "b"}


async def test_streamed_tool_calls_are_reassembled() -> None:
    provider = FakeProvider([FakeProvider.tool_call("multiply", {"a": 6, "b": 7})])
    model = AnyCoreChatModel(provider=provider).bind_tools([multiply])

    merged = None
    async for chunk in model.astream("6 x 7?"):
        merged = chunk if merged is None else merged + chunk
    assert merged is not None
    assert merged.tool_calls[0]["name"] == "multiply"
    assert merged.tool_calls[0]["args"] == {"a": 6, "b": 7}


async def test_full_langgraph_tool_loop() -> None:
    provider = FakeProvider([FakeProvider.tool_call("multiply", {"a": 6, "b": 7}), "It is 42."])
    state = await build_graph(provider).ainvoke({"messages": [("user", "6 x 7?")]})

    assert [type(m).__name__ for m in state["messages"]] == [
        "HumanMessage",
        "AIMessage",
        "ToolMessage",
        "AIMessage",
    ]
    assert state["messages"][2].content == "42"
    assert state["messages"][-1].content == "It is 42."
    # The provider saw the tool result on its second call.
    assert provider.calls[1].messages[-1] == Message.tool(
        "42", tool_call_id="call_multiply", name="multiply"
    )


async def test_graph_inside_an_entrypoint_with_session_memory() -> None:
    provider = FakeProvider(["Hi Ada!", "You are Ada."])
    app = AnyCore(model=provider)
    graph = build_graph(provider)

    @app.entrypoint
    async def handler(payload: dict[str, str], context: Context) -> str:
        history = to_langchain_messages(await context.session.history())
        state = await graph.ainvoke({"messages": [*history, ("user", payload["prompt"])]})
        await context.session.add(*from_langchain_messages(state["messages"][len(history) :]))
        return str(state["messages"][-1].content)

    assert await app.invoke({"prompt": "I'm Ada"}, session_id="s") == "Hi Ada!"
    assert await app.invoke({"prompt": "Who am I?"}, session_id="s") == "You are Ada."
    assert [m.content for m in provider.calls[1].messages] == ["I'm Ada", "Hi Ada!", "Who am I?"]


def test_messages_round_trip_including_provider_extras() -> None:
    original = [
        Message.system("s"),
        Message.user("u"),
        Message.assistant("a", [ToolCall("c1", "t", {"k": 1}, {"thought_signature": "sig"})]),
        Message.tool("r", tool_call_id="c1", name="t"),
    ]
    converted = to_langchain_messages(original)

    assert [type(m) for m in converted] == [SystemMessage, HumanMessage, AIMessage, ToolMessage]
    assert from_langchain_messages(converted) == original


def test_content_blocks_are_flattened() -> None:
    message = HumanMessage(
        content=[{"type": "text", "text": "Hello, "}, {"type": "text", "text": "world"}]
    )
    assert from_langchain_messages([message]) == [Message.user("Hello, world")]
