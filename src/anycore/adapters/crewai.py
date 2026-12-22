"""CrewAI adapter.

:class:`AnyCoreLLM` implements CrewAI's ``BaseLLM`` on top of any
:class:`~anycore.core.model.ModelProvider`, including native tool calling, so
crews run on Bedrock, Azure OpenAI or Vertex AI without LiteLLM model strings
or per-provider configuration.

Requires ``pip install 'anycore[crewai]'``.

Example:
    >>> from crewai import Agent, Crew, Task
    >>> from anycore.adapters.crewai import AnyCoreLLM
    >>>
    >>> @app.entrypoint
    ... async def handler(payload, context):
    ...     llm = AnyCoreLLM(context.model)
    ...     writer = Agent(role="Writer", goal="Write clearly", backstory="...", llm=llm)
    ...     task = Task(description=payload["prompt"], expected_output="A paragraph", agent=writer)
    ...     result = await Crew(agents=[writer], tasks=[task]).kickoff_async()
    ...     return {"result": result.raw}

CrewAI calls models synchronously from worker threads; the adapter bridges those
calls onto a dedicated background event loop. Give the adapter its own provider
instance if you also call the same provider directly from async code.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from anycore.core.errors import MissingDependencyError

try:
    from crewai import BaseLLM
except ImportError as exc:
    raise MissingDependencyError("crewai", "crewai") from exc

from pydantic import Field, PrivateAttr

from anycore._async import run_sync
from anycore.adapters._common import tool_from_openai_schema
from anycore.core.model import ModelProvider
from anycore.core.types import Message, ToolCall

__all__ = ["AnyCoreLLM"]


class AnyCoreLLM(BaseLLM):
    """A CrewAI LLM backed by an anycore provider.

    Args:
        provider: Any :class:`~anycore.core.model.ModelProvider`.
        **options: Standard CrewAI LLM settings such as ``temperature``,
            ``max_tokens``, ``top_p`` or ``stop``; forwarded to every call.
    """

    backend: Any = Field(default=None, exclude=True, repr=False)
    _tool_call_extras: dict[str, dict[str, Any]] = PrivateAttr(default_factory=dict)

    def __init__(self, provider: ModelProvider, **options: Any) -> None:
        options.setdefault(
            "model",
            getattr(provider, "model_id", None) or getattr(provider, "model", None) or "anycore",
        )
        options.setdefault("provider", getattr(provider, "name", "anycore"))
        super().__init__(backend=provider, **options)

    def supports_function_calling(self) -> bool:
        """Tell CrewAI to use native tool calling instead of text-parsed ReAct."""
        return True

    def call(
        self,
        messages: str | list[Any],
        tools: list[dict[str, Any]] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
        from_task: Any = None,
        from_agent: Any = None,
        response_model: Any = None,
    ) -> str | Any:
        """Call the model synchronously (CrewAI's default code path)."""
        return run_sync(self._complete(messages, tools, available_functions))

    async def acall(
        self,
        messages: str | list[Any],
        tools: list[dict[str, Any]] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
        from_task: Any = None,
        from_agent: Any = None,
        response_model: Any = None,
    ) -> str | Any:
        """Call the model asynchronously."""
        return await self._complete(messages, tools, available_functions)

    async def _complete(
        self,
        messages: str | list[Any],
        tools: list[dict[str, Any]] | None,
        available_functions: dict[str, Any] | None,
    ) -> str | Any:
        provider: ModelProvider = self.backend
        response = await provider.chat(
            self._to_messages(messages),
            tools=[tool_from_openai_schema(schema) for schema in tools] if tools else None,
            **self._call_options(),
        )
        self._track_token_usage_internal(
            {
                "prompt_tokens": response.usage.input_tokens,
                "completion_tokens": response.usage.output_tokens,
                "total_tokens": response.usage.total_tokens,
            }
        )
        if not response.tool_calls:
            return response.text

        # Legacy contract: when given the callables, run the tool and return its result.
        first = response.tool_calls[0]
        if available_functions and first.name in available_functions:
            # In a worker thread: the tool may block, or call back into a sync LLM method.
            return await asyncio.to_thread(available_functions[first.name], **first.arguments)

        # Native tool calling: hand the calls back for CrewAI's executor to run.
        for call in response.tool_calls:
            if call.extra:
                self._tool_call_extras[call.id] = call.extra
        return [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
            }
            for call in response.tool_calls
        ]

    def _call_options(self) -> dict[str, Any]:
        options: dict[str, Any] = {
            "temperature": self.temperature,
            "max_tokens": int(self.max_tokens) if self.max_tokens is not None else None,
            "top_p": self.top_p,
            "stop": self.stop or None,
        }
        return {key: value for key, value in options.items() if value is not None}

    def _to_messages(self, messages: str | list[Any]) -> list[Message]:
        """Convert CrewAI's OpenAI-style message dicts to anycore messages."""
        if isinstance(messages, str):
            return [Message.user(messages)]
        converted: list[Message] = []
        for raw in messages:
            message = Message.from_dict(raw)
            if message.tool_calls:
                # Restore provider round-trip data that CrewAI's message format drops.
                message = Message.assistant(
                    message.content,
                    [
                        ToolCall(
                            call.id,
                            call.name,
                            call.arguments,
                            self._tool_call_extras.get(call.id, {}),
                        )
                        for call in message.tool_calls
                    ],
                )
            converted.append(message)
        return converted
