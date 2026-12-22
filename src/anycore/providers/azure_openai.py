"""Azure OpenAI provider, built on Chat Completions.

Install with ``pip install 'anycore[azure]'``.

Example:
    >>> provider = AzureOpenAIProvider(
    ...     model="my-gpt-deployment",
    ...     azure_endpoint="https://my-resource.openai.azure.com",
    ... )
    >>> reply = await provider.chat("Hello!")

Authentication, in order of precedence:

1. ``api_key=...`` or the ``AZURE_OPENAI_API_KEY`` environment variable;
2. ``azure_ad_token_provider=...`` (any callable returning a bearer token);
3. ``credential=...`` (any ``azure.identity`` credential);
4. otherwise **keyless** Microsoft Entra ID auth via ``DefaultAzureCredential``,
   which picks up managed identity, workload identity, ``az login`` and friends.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from typing import Any

from anycore._async import close_stream
from anycore.core.errors import (
    AuthenticationError,
    ConfigurationError,
    InvalidRequestError,
    MissingDependencyError,
    ModelNotFoundError,
    ProviderError,
    ProviderUnavailableError,
    RateLimitError,
)
from anycore.core.tools import Tool
from anycore.core.types import (
    ChatResponse,
    Message,
    MessageLike,
    StopReason,
    StreamEvent,
    ToolCall,
    Usage,
)
from anycore.providers._common import (
    first_set,
    parse_arguments,
    require,
    resolve_model,
    split_system,
    stop_reason_for,
    translate_errors,
)

__all__ = ["AzureOpenAIProvider"]

_PROVIDER = "azure_openai"
_ENTRA_SCOPE = "https://cognitiveservices.azure.com/.default"

_STOP_REASONS: dict[str, StopReason] = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "length": "max_tokens",
    "content_filter": "content_filter",
}


class AzureOpenAIProvider:
    """Azure OpenAI provider (Chat Completions, streaming and tool calling).

    Args:
        model: The **deployment name** of your model. Falls back to the
            ``AZURE_OPENAI_DEPLOYMENT`` environment variable.
        azure_endpoint: Resource endpoint, e.g. ``https://<resource>.openai.azure.com``.
            Falls back to ``AZURE_OPENAI_ENDPOINT``.
        api_key: API key. Falls back to ``AZURE_OPENAI_API_KEY``.
        api_version: Azure OpenAI REST API version.
        credential: An ``azure.identity`` credential for Entra ID auth.
        azure_ad_token_provider: A callable returning an Entra ID bearer token
            (sync or async), for full control over token acquisition.
        max_tokens: Default output token limit for every call.
        temperature: Default sampling temperature.
        top_p: Default nucleus sampling value.
        client: A preconfigured ``openai.AsyncAzureOpenAI`` client.

    Per-call ``**extra`` options are passed to ``chat.completions.create``
    unchanged, e.g. ``response_format={...}``, ``tool_choice="required"`` or ``seed=7``.
    """

    name = _PROVIDER

    def __init__(
        self,
        model: str | None = None,
        azure_endpoint: str | None = None,
        api_key: str | None = None,
        api_version: str = "2024-10-21",
        *,
        credential: Any = None,
        azure_ad_token_provider: Callable[[], str | Awaitable[str]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        client: Any = None,
    ) -> None:
        self.model = resolve_model(
            model, "AZURE_OPENAI_DEPLOYMENT", provider="AzureOpenAIProvider", argument="model"
        )
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.client = (
            client
            if client is not None
            else self._create_client(
                azure_endpoint, api_key, api_version, credential, azure_ad_token_provider
            )
        )

    @staticmethod
    def _create_client(
        azure_endpoint: str | None,
        api_key: str | None,
        api_version: str,
        credential: Any,
        token_provider: Callable[[], str | Awaitable[str]] | None,
    ) -> Any:
        openai = require("openai", extra="azure")
        endpoint = azure_endpoint or os.environ.get("AZURE_OPENAI_ENDPOINT")
        if not endpoint:
            raise ConfigurationError(
                "No Azure OpenAI endpoint configured. Pass azure_endpoint=... "
                "or set the AZURE_OPENAI_ENDPOINT environment variable."
            )

        auth: dict[str, Any]
        key = api_key or os.environ.get("AZURE_OPENAI_API_KEY")
        if key:
            auth = {"api_key": key}
        elif token_provider is not None:
            auth = {"azure_ad_token_provider": token_provider}
        else:
            auth = {"azure_ad_token_provider": _entra_token_provider(credential)}
        return openai.AsyncAzureOpenAI(azure_endpoint=endpoint, api_version=api_version, **auth)

    async def chat(
        self,
        messages: str | Sequence[MessageLike],
        *,
        tools: Sequence[Tool] | None = None,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        stop: Sequence[str] | None = None,
        **extra: Any,
    ) -> ChatResponse:
        """Create a chat completion and return the complete response."""
        request = self._build_request(
            messages, tools, system, temperature, max_tokens, top_p, stop, extra
        )
        with translate_errors(_translate_error):
            completion = await self.client.chat.completions.create(**request)

        if not completion.choices:
            raise ProviderError("The response contained no choices.", provider=_PROVIDER)
        choice = completion.choices[0]
        tool_calls = [
            ToolCall(
                id=call.id,
                name=call.function.name,
                arguments=parse_arguments(call.function.arguments),
            )
            for call in (choice.message.tool_calls or [])
            if getattr(call, "function", None) is not None
        ]
        return ChatResponse(
            message=Message.assistant(choice.message.content or "", tool_calls),
            stop_reason=_stop_reason(choice.finish_reason, bool(tool_calls)),
            usage=_parse_usage(completion.usage),
            model=completion.model or self.model,
            raw=completion,
        )

    async def stream(
        self,
        messages: str | Sequence[MessageLike],
        *,
        tools: Sequence[Tool] | None = None,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        stop: Sequence[str] | None = None,
        **extra: Any,
    ) -> AsyncIterator[StreamEvent]:
        """Create a streaming chat completion and yield events as they arrive."""
        request = self._build_request(
            messages, tools, system, temperature, max_tokens, top_p, stop, extra
        )
        request["stream"] = True
        request.setdefault("stream_options", {"include_usage": True})

        text_parts: list[str] = []
        pending: dict[int, dict[str, Any]] = {}  # tool call index -> partial tool call
        finish_reason: str | None = None
        usage = Usage()
        model = self.model

        with translate_errors(_translate_error):
            chunks = await self.client.chat.completions.create(**request)
            try:
                async for chunk in chunks:
                    model = chunk.model or model
                    if chunk.usage is not None:
                        usage = _parse_usage(chunk.usage)
                    if not chunk.choices:  # Azure emits choice-less chunks (filters, usage)
                        continue
                    choice = chunk.choices[0]
                    finish_reason = choice.finish_reason or finish_reason
                    delta = choice.delta
                    if delta is None:
                        continue
                    if delta.content:
                        text_parts.append(delta.content)
                        yield StreamEvent(type="text", text=delta.content)
                    for fragment in delta.tool_calls or []:
                        partial = pending.setdefault(
                            fragment.index, {"id": "", "name": "", "json": []}
                        )
                        if fragment.id:
                            partial["id"] = fragment.id
                        if fragment.function is not None:
                            if fragment.function.name:
                                partial["name"] = fragment.function.name
                            if fragment.function.arguments:
                                partial["json"].append(fragment.function.arguments)
            finally:
                await close_stream(chunks)

        tool_calls = [
            ToolCall(
                id=partial["id"],
                name=partial["name"],
                arguments=parse_arguments("".join(partial["json"])),
            )
            for _, partial in sorted(pending.items())
        ]
        for call in tool_calls:
            yield StreamEvent(type="tool_call", tool_call=call)
        yield StreamEvent(
            type="done",
            response=ChatResponse(
                message=Message.assistant("".join(text_parts), tool_calls),
                stop_reason=_stop_reason(finish_reason, bool(tool_calls)),
                usage=usage,
                model=model,
            ),
        )

    def _build_request(
        self,
        messages: str | Sequence[MessageLike],
        tools: Sequence[Tool] | None,
        system: str | None,
        temperature: float | None,
        max_tokens: int | None,
        top_p: float | None,
        stop: Sequence[str] | None,
        extra: dict[str, Any],
    ) -> dict[str, Any]:
        system_prompt, conversation = split_system(messages, system)
        chat_messages: list[dict[str, Any]] = []
        if system_prompt:
            chat_messages.append({"role": "system", "content": system_prompt})
        chat_messages.extend(_to_openai_message(message) for message in conversation)

        request: dict[str, Any] = {"model": self.model, "messages": chat_messages}
        options = {
            "temperature": first_set(temperature, self.temperature),
            "max_completion_tokens": first_set(max_tokens, self.max_tokens),
            "top_p": first_set(top_p, self.top_p),
            "stop": list(stop) if stop else None,
        }
        request.update({key: value for key, value in options.items() if value is not None})
        if tools:
            request["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    },
                }
                for tool in tools
            ]
        request.update(extra)
        return request


def _to_openai_message(message: Message) -> dict[str, Any]:
    if message.role == "tool":
        return {
            "role": "tool",
            "tool_call_id": message.tool_call_id or "",
            "content": message.content,
        }
    converted: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.tool_calls:
        converted["content"] = message.content or None
        converted["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
            }
            for call in message.tool_calls
        ]
    return converted


def _parse_usage(usage: Any) -> Usage:
    if usage is None:
        return Usage()
    return Usage(
        input_tokens=int(usage.prompt_tokens or 0),
        output_tokens=int(usage.completion_tokens or 0),
    )


def _stop_reason(native: str | None, has_tool_calls: bool) -> StopReason:
    return stop_reason_for(_STOP_REASONS.get(native or "stop", "other"), has_tool_calls)


def _entra_token_provider(credential: Any) -> Callable[[], Awaitable[str]]:
    """Build an async Entra ID token provider from an ``azure.identity`` credential.

    Token acquisition in ``azure.identity`` is blocking, so it runs in a worker
    thread. The credential caches tokens, making repeat calls cheap.
    """
    try:
        identity = require("azure.identity", extra="azure")
    except MissingDependencyError as exc:
        raise ConfigurationError(
            "No Azure OpenAI credentials configured. Set AZURE_OPENAI_API_KEY, pass "
            "api_key=..., or install azure-identity for keyless Entra ID auth: "
            "pip install 'anycore[azure]'"
        ) from exc
    get_token = identity.get_bearer_token_provider(
        credential if credential is not None else identity.DefaultAzureCredential(),
        _ENTRA_SCOPE,
    )

    async def provider() -> str:
        token: str = await asyncio.to_thread(get_token)
        return token

    return provider


def _translate_error(exc: Exception) -> ProviderError | None:
    """Map an openai / azure-identity exception onto the anycore hierarchy."""
    openai = require("openai", extra="azure")
    status = getattr(exc, "status_code", None)

    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return AuthenticationError(
            f"{_message(exc)} Check the API key or that your identity has the "
            "'Cognitive Services OpenAI User' role on the resource.",
            provider=_PROVIDER,
            status_code=status,
        )
    if isinstance(exc, openai.RateLimitError):
        return RateLimitError(_message(exc), provider=_PROVIDER, status_code=status)
    if isinstance(exc, openai.NotFoundError):
        return ModelNotFoundError(
            f"{_message(exc)} Check that the deployment name and endpoint are correct.",
            provider=_PROVIDER,
            status_code=status,
        )
    if isinstance(exc, (openai.BadRequestError, openai.UnprocessableEntityError)):
        return InvalidRequestError(_message(exc), provider=_PROVIDER, status_code=status)
    if isinstance(exc, (openai.APIConnectionError, openai.InternalServerError)):
        return ProviderUnavailableError(_message(exc), provider=_PROVIDER, status_code=status)
    if isinstance(exc, openai.APIStatusError):
        error_type = ProviderUnavailableError if (status or 0) >= 500 else ProviderError
        return error_type(_message(exc), provider=_PROVIDER, status_code=status)
    if isinstance(exc, openai.OpenAIError):
        return ProviderError(_message(exc), provider=_PROVIDER)
    if type(exc).__module__.startswith("azure."):
        return AuthenticationError(
            f"Could not acquire an Entra ID token ({exc}). Run `az login` or "
            "configure a managed identity.",
            provider=_PROVIDER,
        )
    return None


def _message(exc: Exception) -> str:
    return str(getattr(exc, "message", None) or exc)
