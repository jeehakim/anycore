"""Tests for the CrewAI adapter, run against the real library."""

from __future__ import annotations

import pytest

pytest.importorskip("crewai")

from crewai import Agent, Crew, Task
from crewai.tools import tool as crewai_tool

from anycore import AnyCore, Context, Message, ToolCall
from anycore.adapters.crewai import AnyCoreLLM
from anycore.testing import FakeProvider

WEATHER_SCHEMA = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    },
}


def test_call_returns_text_for_string_and_message_inputs() -> None:
    provider = FakeProvider(["First.", "Second."])
    llm = AnyCoreLLM(provider, temperature=0.3, max_tokens=64, stop=["Observation:"])

    assert llm.call("Hi") == "First."
    assert (
        llm.call([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
        == "Second."
    )

    assert [m.role for m in provider.calls[1].messages] == ["system", "user"]
    assert provider.calls[0].options == {
        "temperature": 0.3,
        "max_tokens": 64,
        "stop": ["Observation:"],
    }


async def test_acall_and_call_work_inside_a_running_event_loop() -> None:
    llm = AnyCoreLLM(FakeProvider(["async", "sync"]))
    assert await llm.acall("Hi") == "async"
    assert llm.call("Hi") == "sync"


def test_model_name_and_capabilities() -> None:
    class NamedProvider(FakeProvider):
        name = "bedrock"
        model_id = "some-model"

    llm = AnyCoreLLM(NamedProvider())
    assert llm.model == "some-model"
    assert llm.provider == "bedrock"
    assert llm.supports_function_calling() is True


def test_native_tool_calls_are_returned_for_crewai_to_execute() -> None:
    provider = FakeProvider([FakeProvider.tool_call("get_weather", {"city": "Seoul"})])
    result = AnyCoreLLM(provider).call("Weather?", tools=[WEATHER_SCHEMA])

    assert result == [
        {
            "id": "call_get_weather",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Seoul"}'},
        }
    ]
    (sent,) = provider.calls[0].tools
    assert (sent.name, sent.description) == ("get_weather", "Get the weather.")


def test_available_functions_are_executed_directly() -> None:
    provider = FakeProvider([FakeProvider.tool_call("get_weather", {"city": "Seoul"})])
    result = AnyCoreLLM(provider).call(
        "Weather?",
        tools=[WEATHER_SCHEMA],
        available_functions={"get_weather": lambda city: f"Sunny in {city}"},
    )
    assert result == "Sunny in Seoul"


def test_tool_history_and_provider_extras_round_trip() -> None:
    call = ToolCall("c1", "get_weather", {"city": "Seoul"}, {"thought_signature": "sig"})
    provider = FakeProvider([Message.assistant(tool_calls=[call]), "Sunny."])
    llm = AnyCoreLLM(provider)

    tool_calls = llm.call("Weather?", tools=[WEATHER_SCHEMA])
    # CrewAI replays the conversation in OpenAI format on the next call.
    llm.call(
        [
            {"role": "user", "content": "Weather?"},
            {"role": "assistant", "content": None, "tool_calls": tool_calls},
            {"role": "tool", "tool_call_id": "c1", "name": "get_weather", "content": "Sunny"},
        ]
    )

    assert provider.calls[1].messages == [
        Message.user("Weather?"),
        Message.assistant(tool_calls=[call]),  # the extra survived the round trip
        Message.tool("Sunny", tool_call_id="c1", name="get_weather"),
    ]


def test_token_usage_is_tracked() -> None:
    llm = AnyCoreLLM(FakeProvider(["four words in reply"]))
    llm.call("three word prompt")
    usage = llm.get_token_usage_summary()
    assert (usage.prompt_tokens, usage.completion_tokens) == (3, 4)


def make_crew(llm: AnyCoreLLM, **agent_options: object) -> Crew:
    analyst = Agent(
        role="Analyst",
        goal="Answer questions accurately",
        backstory="A careful analyst.",
        llm=llm,
        verbose=False,
        **agent_options,
    )
    task = Task(description="Answer: {question}", expected_output="A short answer.", agent=analyst)
    return Crew(agents=[analyst], tasks=[task], verbose=False)


def test_real_crew_kickoff() -> None:
    provider = FakeProvider(["Paris is the capital of France."])
    result = make_crew(AnyCoreLLM(provider)).kickoff(inputs={"question": "Capital of France?"})

    assert result.raw == "Paris is the capital of France."
    assert "Capital of France?" in provider.calls[0].messages[-1].content


def test_real_crew_uses_native_tool_calling() -> None:
    @crewai_tool("multiply")
    def multiply(a: int, b: int) -> int:
        """Multiply two integers."""
        return a * b

    provider = FakeProvider([FakeProvider.tool_call("multiply", {"a": 6, "b": 7}), "It is 42."])
    result = make_crew(AnyCoreLLM(provider), tools=[multiply]).kickoff(
        inputs={"question": "6 x 7?"}
    )

    assert result.raw == "It is 42."
    assert [t.name for t in provider.calls[0].tools] == ["multiply"]
    tool_results = [m for m in provider.calls[1].messages if m.role == "tool"]
    assert tool_results and "42" in tool_results[0].content


async def test_crew_inside_an_entrypoint() -> None:
    app = AnyCore(model=FakeProvider(["Hello from the crew!"]))

    @app.entrypoint
    async def handler(payload: dict[str, str], context: Context) -> dict[str, str]:
        crew = make_crew(AnyCoreLLM(context.model))
        result = await crew.kickoff_async(inputs={"question": payload["prompt"]})
        return {"result": result.raw}

    assert await app.invoke({"prompt": "Hi"}) == {"result": "Hello from the crew!"}


def test_a_tool_may_call_the_llm_again_without_deadlocking() -> None:
    """Legacy tool execution must not block the loop that bridges sync LLM calls."""
    provider = FakeProvider([FakeProvider.tool_call("ask_again", {}), "inner answer"])
    llm = AnyCoreLLM(provider)

    result = llm.call(
        "Start",
        tools=[{"type": "function", "function": {"name": "ask_again", "parameters": {}}}],
        available_functions={"ask_again": lambda: llm.call("Again")},
    )
    assert result == "inner answer"
