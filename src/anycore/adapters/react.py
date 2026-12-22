"""A minimal ReAct-style agent: the reference pattern, with no framework at all.

Every agent framework is, at its core, this loop:

1. Send the conversation and the available tools to the model.
2. If the model answers in text, you are done.
3. If it asks for tools, run them, append the results, and go back to 1.

:class:`ReActAgent` is that loop in one small file on top of a
:class:`~anycore.core.model.ModelProvider`. Use it as-is for simple agents, or
read it to understand exactly what the other adapters delegate to LangGraph,
Strands or CrewAI.

Example:
    >>> from anycore import tool
    >>> from anycore.adapters.react import ReActAgent
    >>>
    >>> @tool
    ... def add(a: int, b: int) -> int:
    ...     '''Add two integers.'''
    ...     return a + b
    >>>
    >>> agent = ReActAgent(model=provider, tools=[add], system="You are a calculator.")
    >>> result = await agent.run("What is 19 + 23?")
    >>> result.text
    '19 + 23 = 42'

Inside an entrypoint, inject the runtime's provider and persist the new turns::

    @app.entrypoint
    async def handler(payload, context):
        agent = ReActAgent(model=context.model, tools=[add])
        result = await agent.run(payload["prompt"], history=await context.session.history())
        await context.session.add(*result.new_messages)
        return {"result": result.text}
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from anycore.core.model import ModelProvider
from anycore.core.tools import Tool
from anycore.core.types import (
    ChatResponse,
    Message,
    MessageLike,
    StopReason,
    ToolCall,
    Usage,
    coerce_messages,
)

__all__ = ["AgentEvent", "AgentResult", "ReActAgent"]


@dataclass(frozen=True, slots=True)
class AgentResult:
    """The outcome of one agent run.

    Attributes:
        text: The final answer.
        new_messages: Every message produced by this run, starting with the
            user's input: exactly what to append to a session.
        usage: Token usage summed over all model calls.
        steps: Number of model calls made.
        stop_reason: Why the run ended; ``"other"`` when ``max_steps`` was
            reached while the model was still asking for tools.
    """

    text: str
    new_messages: list[Message]
    usage: Usage = field(default_factory=Usage)
    steps: int = 0
    stop_reason: StopReason = "end_turn"


@dataclass(frozen=True, slots=True)
class AgentEvent:
    """One event of a streamed agent run.

    - ``"text"``: ``text`` is the next piece of the model's answer.
    - ``"tool_call"``: the model requested ``tool_call``.
    - ``"tool_result"``: ``tool_call`` finished and produced ``text``.
    - ``"done"``: the run is over; ``result`` holds the :class:`AgentResult`.
    """

    type: Literal["text", "tool_call", "tool_result", "done"]
    text: str = ""
    tool_call: ToolCall | None = None
    result: AgentResult | None = None


class ReActAgent:
    """A reason-act loop over any :class:`~anycore.core.model.ModelProvider`.

    Args:
        model: The provider that powers the agent.
        tools: Tools the model may call. Each needs a callable attached
            (use the :func:`~anycore.core.tools.tool` decorator).
        system: System prompt.
        max_steps: Upper bound on model calls per run, as a runaway guard.
        **model_options: Options forwarded to every model call
            (``temperature``, ``max_tokens``, ...).
    """

    def __init__(
        self,
        model: ModelProvider,
        tools: Sequence[Tool] = (),
        *,
        system: str | None = None,
        max_steps: int = 10,
        **model_options: Any,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        self.model = model
        self.tools = list(tools)
        self.system = system
        self.max_steps = max_steps
        self.model_options = model_options
        self._tools_by_name = {tool.name: tool for tool in self.tools}

    async def run(
        self,
        prompt: str | MessageLike | Sequence[MessageLike],
        *,
        history: Sequence[MessageLike] = (),
    ) -> AgentResult:
        """Run the loop to completion and return the final result.

        Args:
            prompt: The new user input (a string, or one or more messages).
            history: Earlier turns of the conversation, e.g. from a session.
        """
        result: AgentResult | None = None
        async for event in self.stream(prompt, history=history):
            if event.type == "done":
                result = event.result
        assert result is not None  # stream() always ends with a "done" event
        return result

    async def stream(
        self,
        prompt: str | MessageLike | Sequence[MessageLike],
        *,
        history: Sequence[MessageLike] = (),
    ) -> AsyncIterator[AgentEvent]:
        """Run the loop, yielding text deltas and tool activity as they happen."""
        new_messages = coerce_messages(prompt)
        conversation = [*coerce_messages(history), *new_messages]
        usage = Usage()
        response: ChatResponse | None = None
        steps = 0

        while steps < self.max_steps:
            steps += 1
            # 1. Ask the model, streaming its answer.
            async for event in self.model.stream(
                conversation, tools=self.tools or None, system=self.system, **self.model_options
            ):
                if event.type == "text":
                    yield AgentEvent(type="text", text=event.text)
                elif event.type == "tool_call":
                    yield AgentEvent(type="tool_call", tool_call=event.tool_call)
                elif event.type == "done":
                    response = event.response
            assert response is not None  # providers always end with a "done" event

            usage += response.usage
            conversation.append(response.message)
            new_messages.append(response.message)

            # 2. No tool calls: the model has answered.
            if not response.tool_calls:
                break

            # 3. Run the requested tools (concurrently) and feed the results back.
            outputs = await asyncio.gather(*(self._execute(call) for call in response.tool_calls))
            for call, output in zip(response.tool_calls, outputs, strict=True):
                yield AgentEvent(type="tool_result", tool_call=call, text=output)
                result_message = Message.tool(output, tool_call_id=call.id, name=call.name)
                conversation.append(result_message)
                new_messages.append(result_message)

        assert response is not None
        finished = not response.tool_calls
        yield AgentEvent(
            type="done",
            result=AgentResult(
                text=response.text,
                new_messages=new_messages,
                usage=usage,
                steps=steps,
                stop_reason=response.stop_reason if finished else "other",
            ),
        )

    async def _execute(self, call: ToolCall) -> str:
        """Run one tool call and return its result as text.

        Failures are returned to the model as text rather than raised, so it can
        read the error and try again with different arguments.
        """
        tool = self._tools_by_name.get(call.name)
        if tool is None:
            known = ", ".join(sorted(self._tools_by_name)) or "none"
            return f"Error: unknown tool '{call.name}'. Available tools: {known}."
        try:
            output = await tool.run(call.arguments)
        except Exception as exc:
            return f"Error: {type(exc).__name__}: {exc}"
        if isinstance(output, str):
            return output
        try:
            return json.dumps(output, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return str(output)
