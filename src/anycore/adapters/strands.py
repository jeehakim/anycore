"""Strands Agents adapter.

:class:`AnyCoreModel` implements the Strands ``Model`` interface on top of any
:class:`~anycore.core.model.ModelProvider`, so a Strands ``Agent`` (tools,
hooks, conversation management and all) can run on Bedrock, Azure OpenAI or
Vertex AI by swapping one object.

Requires ``pip install 'anycore[strands]'``.

Example:
    >>> from strands import Agent
    >>> from anycore.adapters.strands import AnyCoreModel
    >>>
    >>> @app.entrypoint
    ... async def handler(payload, context):
    ...     agent = Agent(model=AnyCoreModel(context.model), tools=[...])
    ...     result = await agent.invoke_async(payload["prompt"])
    ...     return {"result": str(result)}
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, AsyncIterable, Sequence
from typing import Any, TypeVar

from anycore.core.errors import MissingDependencyError, ProviderUnavailableError, RateLimitError

try:
    from strands.models.model import Model
    from strands.types.exceptions import ModelThrottledException
except ImportError as exc:
    raise MissingDependencyError("strands", "strands") from exc

from anycore.core.model import ModelProvider
from anycore.core.tools import Tool
from anycore.core.types import ChatResponse, Message, StopReason, ToolCall

__all__ = ["AnyCoreModel"]

T = TypeVar("T")

_THOUGHT_SIGNATURE = "thought_signature"

# anycore stop reason -> Strands (Bedrock-style) stop reason
_STOP_REASONS: dict[StopReason, str] = {
    "end_turn": "end_turn",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "stop_sequence": "stop_sequence",
    "content_filter": "content_filtered",
    "other": "end_turn",
}


class AnyCoreModel(Model):
    """A Strands model backed by an anycore provider.

    Args:
        provider: Any :class:`~anycore.core.model.ModelProvider`.
        **model_options: Options forwarded to every provider call
            (``temperature``, ``max_tokens``, ...). Also readable and updatable
            through the standard Strands ``get_config`` / ``update_config``.
    """

    def __init__(self, provider: ModelProvider, **model_options: Any) -> None:
        self.provider = provider
        self.config: dict[str, Any] = dict(model_options)

    def update_config(self, **model_config: Any) -> None:
        """Update the options sent with every model call."""
        self.config.update(model_config)

    def get_config(self) -> dict[str, Any]:
        """Return the options sent with every model call."""
        return self.config

    async def stream(
        self,
        messages: Any,
        tool_specs: list[Any] | None = None,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterable[Any]:
        """Stream a model response as Strands (Bedrock Converse-style) events."""
        yield {"messageStart": {"role": "assistant"}}

        text_open = False
        response: ChatResponse | None = None
        try:
            async for event in self.provider.stream(
                _from_strands_messages(messages),
                tools=_from_tool_specs(tool_specs),
                system=system_prompt,
                **self._provider_options(),
            ):
                if event.type == "text":
                    if not text_open:
                        yield {"contentBlockStart": {"start": {}}}
                        text_open = True
                    yield {"contentBlockDelta": {"delta": {"text": event.text}}}
                elif event.type == "tool_call" and event.tool_call is not None:
                    if text_open:
                        yield {"contentBlockStop": {}}
                        text_open = False
                    call = event.tool_call
                    tool_use: dict[str, Any] = {"toolUseId": call.id, "name": call.name}
                    if call.extra.get(_THOUGHT_SIGNATURE):
                        tool_use["reasoningSignature"] = call.extra[_THOUGHT_SIGNATURE]
                    yield {"contentBlockStart": {"start": {"toolUse": tool_use}}}
                    yield {
                        "contentBlockDelta": {
                            "delta": {"toolUse": {"input": json.dumps(call.arguments)}}
                        }
                    }
                    yield {"contentBlockStop": {}}
                elif event.type == "done":
                    response = event.response
        except RateLimitError as exc:
            raise ModelThrottledException(str(exc)) from exc

        if text_open:
            yield {"contentBlockStop": {}}
        if response is None:
            raise ProviderUnavailableError(
                "The provider stream ended without a final response.",
                provider=getattr(self.provider, "name", "unknown"),
            )
        yield {"messageStop": {"stopReason": _STOP_REASONS[response.stop_reason]}}
        yield {
            "metadata": {
                "usage": {
                    "inputTokens": response.usage.input_tokens,
                    "outputTokens": response.usage.output_tokens,
                    "totalTokens": response.usage.total_tokens,
                },
                "metrics": {"latencyMs": 0},
            }
        }

    async def structured_output(
        self,
        output_model: type[T],
        prompt: Any,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[dict[str, T | Any], None]:
        """Produce a validated ``output_model`` instance by asking the model to call a tool."""
        schema_tool = Tool(
            name=output_model.__name__,
            description=(
                output_model.__doc__ or f"Return the answer as a {output_model.__name__}."
            ).strip(),
            parameters=output_model.model_json_schema(),  # type: ignore[attr-defined]
        )
        instruction = f"Respond by calling the `{schema_tool.name}` tool exactly once."
        response = await self.provider.chat(
            _from_strands_messages(prompt),
            tools=[schema_tool],
            system=f"{system_prompt}\n\n{instruction}" if system_prompt else instruction,
            **self._provider_options(),
        )
        call = next((c for c in response.tool_calls if c.name == schema_tool.name), None)
        if call is None:
            raise ValueError(
                f"The model did not return structured output for {schema_tool.name}: "
                f"{response.text!r}"
            )
        yield {"output": output_model(**call.arguments)}

    def _provider_options(self) -> dict[str, Any]:
        # ``model_id`` and friends are Strands bookkeeping, not provider call options.
        ignored = {"model_id", "context_window_limit", "model_info"}
        return {key: value for key, value in self.config.items() if key not in ignored}


def _from_tool_specs(tool_specs: Sequence[Any] | None) -> list[Tool] | None:
    if not tool_specs:
        return None
    return [
        Tool(
            name=spec["name"],
            description=spec.get("description", ""),
            parameters=spec.get("inputSchema", {}).get("json")
            or {"type": "object", "properties": {}},
        )
        for spec in tool_specs
    ]


def _from_strands_messages(messages: Any) -> list[Message]:
    """Convert Strands (Bedrock Converse-style) messages to anycore messages.

    One Strands message can hold several tool results; each becomes its own
    ``tool`` message, placed before any text from the same turn.
    """
    if isinstance(messages, str):
        return [Message.user(messages)]

    converted: list[Message] = []
    tool_names: dict[str, str] = {}
    for message in messages:
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        tool_results: list[Message] = []
        for block in message.get("content", []):
            if "text" in block:
                text_parts.append(block["text"])
            elif "toolUse" in block:
                tool_use = block["toolUse"]
                tool_names[tool_use["toolUseId"]] = tool_use["name"]
                signature = tool_use.get("reasoningSignature")
                tool_calls.append(
                    ToolCall(
                        id=tool_use["toolUseId"],
                        name=tool_use["name"],
                        arguments=dict(tool_use.get("input") or {}),
                        extra={_THOUGHT_SIGNATURE: signature} if signature else {},
                    )
                )
            elif "toolResult" in block:
                result = block["toolResult"]
                tool_results.append(
                    Message.tool(
                        _tool_result_text(result),
                        tool_call_id=result["toolUseId"],
                        name=tool_names.get(result["toolUseId"]),
                    )
                )
        converted.extend(tool_results)
        text = "".join(text_parts)
        if message["role"] == "assistant":
            if text or tool_calls:
                converted.append(Message.assistant(text, tool_calls))
        elif text:
            converted.append(Message.user(text))
    return converted


def _tool_result_text(result: dict[str, Any]) -> str:
    parts: list[str] = []
    for item in result.get("content", []):
        if "text" in item:
            parts.append(item["text"])
        elif "json" in item:
            parts.append(json.dumps(item["json"], ensure_ascii=False, default=str))
    text = "\n".join(parts)
    return f"Error: {text}" if result.get("status") == "error" else text
