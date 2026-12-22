"""LangGraph / LangChain adapter.

LangGraph talks to models through LangChain's chat-model interface.
:class:`AnyCoreChatModel` implements that interface on top of any
:class:`~anycore.core.model.ModelProvider`, so graphs, ``ToolNode`` and
``bind_tools`` work unchanged while the cloud underneath stays swappable.

Requires ``pip install 'anycore[langgraph]'``.

Example:
    >>> from langgraph.prebuilt import create_react_agent
    >>> from anycore.adapters.langgraph import AnyCoreChatModel
    >>>
    >>> graph = create_react_agent(AnyCoreChatModel(provider=provider), tools=[...])
    >>>
    >>> @app.entrypoint
    ... async def handler(payload, context):
    ...     state = await graph.ainvoke({"messages": [("user", payload["prompt"])]})
    ...     return {"result": state["messages"][-1].text}

:func:`to_langchain_messages` and :func:`from_langchain_messages` convert
between anycore and LangChain messages, e.g. to keep graph history in an
anycore session store.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

from anycore.core.errors import MissingDependencyError

try:
    from langchain_core.callbacks import (
        AsyncCallbackManagerForLLMRun,
        CallbackManagerForLLMRun,
    )
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import (
        AIMessage,
        AIMessageChunk,
        BaseMessage,
        HumanMessage,
        SystemMessage,
        ToolMessage,
    )
    from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
    from langchain_core.runnables import Runnable
    from langchain_core.tools import BaseTool
    from langchain_core.utils.function_calling import convert_to_openai_tool
except ImportError as exc:
    raise MissingDependencyError("langchain_core", "langgraph") from exc

from pydantic import ConfigDict, Field

from anycore._async import run_sync
from anycore.adapters._common import tool_from_openai_schema
from anycore.core.model import ModelProvider
from anycore.core.types import ChatResponse, Message, ToolCall

__all__ = ["AnyCoreChatModel", "from_langchain_messages", "to_langchain_messages"]

_EXTRA_KEY = "anycore_tool_call_extra"


class AnyCoreChatModel(BaseChatModel):
    """A LangChain chat model backed by an anycore provider.

    Args:
        provider: Any :class:`~anycore.core.model.ModelProvider`.
        model_options: Options forwarded to every provider call
            (``temperature``, ``max_tokens``, ...).

    Supports sync and async invocation, token streaming, and tool calling via
    ``bind_tools``. ``tool_choice``, ``strict`` and ``parallel_tool_calls`` are
    accepted for interface compatibility but not forwarded, because providers do
    not share a common way to express them.

    Prefer the async methods (``ainvoke``, ``astream``). The sync ones run the
    provider on anycore's background event loop; do not mix sync and async calls
    on one provider instance, because async HTTP clients are bound to the event
    loop that first used them.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    provider: Any
    model_options: dict[str, Any] = Field(default_factory=dict)

    @property
    def _llm_type(self) -> str:
        return f"anycore-{getattr(self.provider, 'name', type(self.provider).__name__)}"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, AIMessage]:
        """Bind tools (LangChain tools, functions, Pydantic models or OpenAI-style dicts)."""
        return self.bind(tools=[convert_to_openai_tool(tool) for tool in tools], **kwargs)

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        provider: ModelProvider = self.provider
        response = await provider.chat(
            from_langchain_messages(messages), **self._call_options(stop, kwargs)
        )
        return ChatResult(generations=[ChatGeneration(message=_to_ai_message(response))])

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return run_sync(self._agenerate(messages, stop=stop, **kwargs))

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        provider: ModelProvider = self.provider
        tool_index = 0
        async for event in provider.stream(
            from_langchain_messages(messages), **self._call_options(stop, kwargs)
        ):
            if event.type == "text":
                chunk = ChatGenerationChunk(message=AIMessageChunk(content=event.text))
                if run_manager is not None:
                    await run_manager.on_llm_new_token(event.text, chunk=chunk)
                yield chunk
            elif event.type == "tool_call" and event.tool_call is not None:
                call = event.tool_call
                yield ChatGenerationChunk(
                    message=AIMessageChunk(
                        content="",
                        tool_call_chunks=[
                            {
                                "type": "tool_call_chunk",
                                "id": call.id,
                                "name": call.name,
                                "args": json.dumps(call.arguments),
                                "index": tool_index,
                            }
                        ],
                        additional_kwargs=_extra_kwargs([call]),
                    )
                )
                tool_index += 1
            elif event.type == "done" and event.response is not None:
                yield ChatGenerationChunk(
                    message=AIMessageChunk(
                        content="",
                        usage_metadata=_usage_metadata(event.response),
                        response_metadata=_response_metadata(event.response),
                    )
                )

    def _call_options(self, stop: list[str] | None, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Merge instance options with per-call options into provider keyword arguments."""
        options = {**self.model_options, **kwargs}
        for openai_only in ("tool_choice", "strict", "parallel_tool_calls"):
            options.pop(openai_only, None)
        tools = options.pop("tools", None)
        if tools:
            options["tools"] = [tool_from_openai_schema(schema) for schema in tools]
        if stop:
            options["stop"] = stop
        return options


def to_langchain_messages(messages: Sequence[Message]) -> list[BaseMessage]:
    """Convert anycore messages to LangChain messages."""
    converted: list[BaseMessage] = []
    for message in messages:
        if message.role == "system":
            converted.append(SystemMessage(content=message.content))
        elif message.role == "user":
            converted.append(HumanMessage(content=message.content))
        elif message.role == "tool":
            converted.append(
                ToolMessage(
                    content=message.content,
                    tool_call_id=message.tool_call_id or "",
                    name=message.name,
                )
            )
        else:
            converted.append(
                AIMessage(
                    content=message.content,
                    tool_calls=[
                        {"type": "tool_call", "id": c.id, "name": c.name, "args": c.arguments}
                        for c in message.tool_calls
                    ],
                    additional_kwargs=_extra_kwargs(message.tool_calls),
                )
            )
    return converted


def from_langchain_messages(messages: Sequence[BaseMessage]) -> list[Message]:
    """Convert LangChain messages to anycore messages."""
    converted: list[Message] = []
    for message in messages:
        text = Message.from_dict({"role": "user", "content": message.content}).content
        if isinstance(message, SystemMessage):
            converted.append(Message.system(text))
        elif isinstance(message, ToolMessage):
            converted.append(
                Message.tool(text, tool_call_id=message.tool_call_id, name=message.name)
            )
        elif isinstance(message, AIMessage):
            extras = message.additional_kwargs.get(_EXTRA_KEY, {})
            converted.append(
                Message.assistant(
                    text,
                    [
                        ToolCall(
                            id=call.get("id") or "",
                            name=call["name"],
                            arguments=dict(call.get("args") or {}),
                            extra=dict(extras.get(call.get("id") or "", {})),
                        )
                        for call in message.tool_calls
                    ],
                )
            )
        else:
            converted.append(Message.user(text))
    return converted


def _to_ai_message(response: ChatResponse) -> AIMessage:
    return AIMessage(
        content=response.text,
        tool_calls=[
            {"type": "tool_call", "id": c.id, "name": c.name, "args": c.arguments}
            for c in response.tool_calls
        ],
        additional_kwargs=_extra_kwargs(response.tool_calls),
        usage_metadata=_usage_metadata(response),
        response_metadata=_response_metadata(response),
    )


def _extra_kwargs(calls: Sequence[ToolCall]) -> dict[str, Any]:
    """Carry provider round-trip data (e.g. Gemini thought signatures) through LangChain."""
    extras = {call.id: call.extra for call in calls if call.extra}
    return {_EXTRA_KEY: extras} if extras else {}


def _usage_metadata(response: ChatResponse) -> Any:
    return {
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
        "total_tokens": response.usage.total_tokens,
    }


def _response_metadata(response: ChatResponse) -> dict[str, Any]:
    return {"stop_reason": response.stop_reason, "model_name": response.model}
