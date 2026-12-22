"""AWS Bedrock provider, built on the Converse API.

Converse gives one request/response shape for every model family on Bedrock
(Anthropic, Amazon Nova, Meta, Mistral, ...), so this provider works with any
model that supports it. Install with ``pip install 'anycore[aws]'``.

Example:
    >>> provider = BedrockProvider(model_id="global.anthropic.claude-sonnet-5")
    >>> reply = await provider.chat("Hello!", system="Be brief.", max_tokens=200)
    >>> reply.text

Credentials and region come from the standard boto3 chain (environment
variables, shared config, IAM role, SSO). boto3 is synchronous, so calls run in
worker threads and never block the event loop.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from typing import Any

from anycore._async import iterate_in_thread
from anycore.core.errors import (
    AuthenticationError,
    ConfigurationError,
    InvalidRequestError,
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

__all__ = ["BedrockProvider"]

_PROVIDER = "bedrock"

_STOP_REASONS: dict[str, StopReason] = {
    "end_turn": "end_turn",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "model_context_window_exceeded": "max_tokens",
    "stop_sequence": "stop_sequence",
    "guardrail_intervened": "content_filter",
    "content_filtered": "content_filter",
}

_EMPTY_TOOL_RESULT = "(no output)"

_ERROR_TYPES: dict[str, type[ProviderError]] = {
    "AccessDeniedException": AuthenticationError,
    "UnrecognizedClientException": AuthenticationError,
    "ExpiredTokenException": AuthenticationError,
    "InvalidSignatureException": AuthenticationError,
    "ThrottlingException": RateLimitError,
    "TooManyRequestsException": RateLimitError,
    "ServiceQuotaExceededException": RateLimitError,
    "ValidationException": InvalidRequestError,
    "ResourceNotFoundException": ModelNotFoundError,
    "ModelNotReadyException": ProviderUnavailableError,
    "ModelTimeoutException": ProviderUnavailableError,
    "ModelErrorException": ProviderUnavailableError,
    "ModelStreamErrorException": ProviderUnavailableError,
    "InternalServerException": ProviderUnavailableError,
    "ServiceUnavailableException": ProviderUnavailableError,
}


class BedrockProvider:
    """Amazon Bedrock provider (Converse / ConverseStream).

    Args:
        model_id: Model or inference-profile id, e.g.
            ``"global.anthropic.claude-sonnet-5"``. Falls back to the
            ``BEDROCK_MODEL_ID`` environment variable.
        region: AWS region. Defaults to the region resolved by boto3
            (``AWS_REGION`` / ``AWS_DEFAULT_REGION`` / shared config).
        max_tokens: Default output token limit for every call.
        temperature: Default sampling temperature.
        top_p: Default nucleus sampling value.
        client: A preconfigured ``bedrock-runtime`` boto3 client. Use this for
            custom sessions, profiles, retries or endpoints.

    Per-call ``**extra`` options are merged into the Converse request, e.g.
    ``guardrailConfig={...}`` or ``additionalModelRequestFields={...}``.
    """

    name = _PROVIDER

    def __init__(
        self,
        model_id: str | None = None,
        region: str | None = None,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        client: Any = None,
    ) -> None:
        self.model_id = resolve_model(
            model_id, "BEDROCK_MODEL_ID", provider="BedrockProvider", argument="model_id"
        )
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.client = client if client is not None else self._create_client(region)

    @staticmethod
    def _create_client(region: str | None) -> Any:
        boto3 = require("boto3", extra="aws")
        botocore_exceptions = require("botocore.exceptions", extra="aws")
        try:
            return boto3.client("bedrock-runtime", region_name=region)
        except botocore_exceptions.NoRegionError as exc:
            raise ConfigurationError(
                "No AWS region configured for BedrockProvider. Pass region=... "
                "or set the AWS_REGION environment variable."
            ) from exc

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
        """Call ``Converse`` and return the complete response."""
        request = self._build_request(
            messages, tools, system, temperature, max_tokens, top_p, stop, extra
        )
        with translate_errors(_translate_error):
            response = await asyncio.to_thread(self.client.converse, **request)

        text, tool_calls = _parse_content(response.get("output", {}).get("message", {}))
        return ChatResponse(
            message=Message.assistant(text, tool_calls),
            stop_reason=_stop_reason(response.get("stopReason"), bool(tool_calls)),
            usage=_parse_usage(response.get("usage")),
            model=self.model_id,
            raw=response,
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
        """Call ``ConverseStream`` and yield events as they arrive."""
        request = self._build_request(
            messages, tools, system, temperature, max_tokens, top_p, stop, extra
        )
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        pending: dict[int, dict[str, Any]] = {}  # content block index -> partial tool call
        stop_reason: str | None = None
        usage = Usage()

        with translate_errors(_translate_error):
            response = await asyncio.to_thread(self.client.converse_stream, **request)
            async for event in iterate_in_thread(response["stream"]):
                if "contentBlockStart" in event:
                    block = event["contentBlockStart"]
                    tool_use = block.get("start", {}).get("toolUse")
                    if tool_use:
                        pending[block.get("contentBlockIndex", 0)] = {
                            "id": tool_use["toolUseId"],
                            "name": tool_use["name"],
                            "json": [],
                        }
                elif "contentBlockDelta" in event:
                    block = event["contentBlockDelta"]
                    delta = block.get("delta", {})
                    if delta.get("text"):
                        text_parts.append(delta["text"])
                        yield StreamEvent(type="text", text=delta["text"])
                    elif "toolUse" in delta:
                        index = block.get("contentBlockIndex", 0)
                        if index in pending:
                            pending[index]["json"].append(delta["toolUse"].get("input", ""))
                elif "contentBlockStop" in event:
                    partial = pending.pop(
                        event["contentBlockStop"].get("contentBlockIndex", 0), None
                    )
                    if partial:
                        call = ToolCall(
                            id=partial["id"],
                            name=partial["name"],
                            arguments=parse_arguments("".join(partial["json"])),
                        )
                        tool_calls.append(call)
                        yield StreamEvent(type="tool_call", tool_call=call)
                elif "messageStop" in event:
                    stop_reason = event["messageStop"].get("stopReason")
                elif "metadata" in event:
                    usage = _parse_usage(event["metadata"].get("usage"))

        yield StreamEvent(
            type="done",
            response=ChatResponse(
                message=Message.assistant("".join(text_parts), tool_calls),
                stop_reason=_stop_reason(stop_reason, bool(tool_calls)),
                usage=usage,
                model=self.model_id,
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
        request: dict[str, Any] = {
            "modelId": self.model_id,
            "messages": _to_converse_messages(conversation),
        }
        if system_prompt:
            request["system"] = [{"text": system_prompt}]

        inference = {
            "maxTokens": first_set(max_tokens, self.max_tokens),
            "temperature": first_set(temperature, self.temperature),
            "topP": first_set(top_p, self.top_p),
            "stopSequences": list(stop) if stop else None,
        }
        inference = {key: value for key, value in inference.items() if value is not None}
        if inference:
            request["inferenceConfig"] = inference

        if tools:
            request["toolConfig"] = {
                "tools": [
                    {
                        "toolSpec": {
                            "name": tool.name,
                            # Converse rejects an empty description.
                            "description": tool.description or tool.name,
                            "inputSchema": {"json": tool.parameters},
                        }
                    }
                    for tool in tools
                ]
            }
        request.update(extra)
        return request


def _to_converse_messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """Convert to Converse messages.

    Converse requires strictly alternating user/assistant turns and expects tool
    results inside a *user* turn, so consecutive same-role messages are merged.
    """
    converted: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "tool":
            role = "user"
            blocks: list[dict[str, Any]] = [
                {
                    "toolResult": {
                        "toolUseId": message.tool_call_id or "",
                        # Converse rejects blank text, and a tool may return nothing.
                        "content": [{"text": message.content or _EMPTY_TOOL_RESULT}],
                    }
                }
            ]
        else:
            role = message.role
            blocks = [{"text": message.content}] if message.content.strip() else []
            blocks += [
                {"toolUse": {"toolUseId": call.id, "name": call.name, "input": call.arguments}}
                for call in message.tool_calls
            ]
        if not blocks:
            continue
        if converted and converted[-1]["role"] == role:
            converted[-1]["content"].extend(blocks)
        else:
            converted.append({"role": role, "content": blocks})
    return converted


def _parse_content(message: dict[str, Any]) -> tuple[str, list[ToolCall]]:
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    for block in message.get("content", []):
        if "text" in block:
            text_parts.append(block["text"])
        elif "toolUse" in block:
            tool_use = block["toolUse"]
            tool_calls.append(
                ToolCall(
                    id=tool_use["toolUseId"],
                    name=tool_use["name"],
                    arguments=dict(tool_use.get("input") or {}),
                )
            )
    return "".join(text_parts), tool_calls


def _parse_usage(usage: dict[str, Any] | None) -> Usage:
    usage = usage or {}
    return Usage(
        input_tokens=int(usage.get("inputTokens", 0)),
        output_tokens=int(usage.get("outputTokens", 0)),
    )


def _stop_reason(native: str | None, has_tool_calls: bool) -> StopReason:
    return stop_reason_for(_STOP_REASONS.get(native or "end_turn", "other"), has_tool_calls)


def _translate_error(exc: Exception) -> ProviderError | None:
    """Map a botocore exception onto the anycore hierarchy (``None`` if it is not one)."""
    botocore_exceptions = require("botocore.exceptions", extra="aws")

    if isinstance(exc, botocore_exceptions.ClientError):
        error = exc.response.get("Error", {})
        code = error.get("Code", "Unknown")
        # Errors raised inside an event stream are named in camelCase.
        code = code[:1].upper() + code[1:]
        message = error.get("Message", str(exc))
        status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if code == "AccessDeniedException":
            message += (
                " Check that your IAM identity allows bedrock:InvokeModel and that access "
                "to this model is enabled in the Bedrock console."
            )
        elif code == "ValidationException" and "on-demand throughput" in message:
            message += (
                " This model must be called through an inference profile: prefix the model "
                "id with a geography such as 'us.' or 'global.'."
            )
        elif code == "ValidationException" and "toolConfig" in message:
            message += (
                " Bedrock needs the tool definitions whenever the conversation contains tool "
                "calls: pass the same tools=... you used earlier in this conversation."
            )
        error_type = _ERROR_TYPES.get(code, ProviderError)
        return error_type(f"{code}: {message}", provider=_PROVIDER, status_code=status)

    if isinstance(
        exc,
        (
            botocore_exceptions.NoCredentialsError,
            botocore_exceptions.PartialCredentialsError,
            botocore_exceptions.TokenRetrievalError,
            botocore_exceptions.SSOError,
        ),
    ):
        return AuthenticationError(
            f"AWS credentials are missing or expired ({exc}). Configure them with "
            "`aws configure`, `aws sso login`, or the AWS_ACCESS_KEY_ID / "
            "AWS_SECRET_ACCESS_KEY environment variables.",
            provider=_PROVIDER,
        )
    if isinstance(
        exc,
        (
            botocore_exceptions.EndpointConnectionError,
            botocore_exceptions.ConnectTimeoutError,
            botocore_exceptions.ReadTimeoutError,
            botocore_exceptions.ConnectionClosedError,
        ),
    ):
        return ProviderUnavailableError(str(exc), provider=_PROVIDER)
    if isinstance(exc, botocore_exceptions.ParamValidationError):
        return InvalidRequestError(str(exc), provider=_PROVIDER)
    if isinstance(exc, botocore_exceptions.BotoCoreError):
        return ProviderError(str(exc), provider=_PROVIDER)
    return None
