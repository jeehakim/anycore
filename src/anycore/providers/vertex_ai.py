"""Google Vertex AI / Gemini provider, built on the ``google-genai`` SDK.

Install with ``pip install 'anycore[gcp]'``.

Example:
    >>> provider = VertexAIProvider(model="gemini-3.5-flash", project="my-project")
    >>> reply = await provider.chat("Hello!")

By default the provider talks to **Vertex AI** using Application Default
Credentials (``gcloud auth application-default login``, a service account, or
workload identity). Pass ``api_key=...`` to use the **Gemini Developer API**
instead; everything else stays the same.
"""

from __future__ import annotations

import base64
from collections.abc import AsyncIterator, Sequence
from typing import Any

from anycore._async import close_stream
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
    new_tool_call_id,
    require,
    resolve_model,
    split_system,
    stop_reason_for,
    translate_errors,
)

__all__ = ["VertexAIProvider"]

_PROVIDER = "vertex_ai"
_THOUGHT_SIGNATURE = "thought_signature"

_STOP_REASONS: dict[str, StopReason] = {
    "STOP": "end_turn",
    "MAX_TOKENS": "max_tokens",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    "BLOCKLIST": "content_filter",
    "PROHIBITED_CONTENT": "content_filter",
    "SPII": "content_filter",
    "MODEL_ARMOR": "content_filter",
}

_ERROR_TYPES: dict[int, type[ProviderError]] = {
    400: InvalidRequestError,
    401: AuthenticationError,
    403: AuthenticationError,
    404: ModelNotFoundError,
    408: ProviderUnavailableError,
    429: RateLimitError,
}


class VertexAIProvider:
    """Google Vertex AI / Gemini provider (generate content, streaming, function calling).

    Args:
        model: Gemini model id, e.g. ``"gemini-3.5-flash"``. Falls back to the
            ``VERTEX_MODEL`` environment variable.
        project: Google Cloud project. Falls back to ``GOOGLE_CLOUD_PROJECT``.
        location: Vertex AI location, e.g. ``"us-central1"`` or ``"global"``.
            Falls back to ``GOOGLE_CLOUD_LOCATION``.
        api_key: Gemini Developer API key. When given, the Gemini API is used
            instead of Vertex AI and ``project`` / ``location`` are ignored.
        credentials: Explicit ``google.auth`` credentials for Vertex AI.
        max_tokens: Default output token limit for every call.
        temperature: Default sampling temperature.
        top_p: Default nucleus sampling value.
        client: A preconfigured ``google.genai.Client``.

    Per-call ``**extra`` options become ``GenerateContentConfig`` fields, e.g.
    ``thinking_config={...}``, ``safety_settings=[...]`` or ``response_mime_type=...``.
    """

    name = _PROVIDER

    def __init__(
        self,
        model: str | None = None,
        project: str | None = None,
        location: str | None = None,
        *,
        api_key: str | None = None,
        credentials: Any = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        client: Any = None,
    ) -> None:
        self.model = resolve_model(
            model, "VERTEX_MODEL", provider="VertexAIProvider", argument="model"
        )
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self._types = require("google.genai.types", extra="gcp")
        self.client = (
            client
            if client is not None
            else self._create_client(project, location, api_key, credentials)
        )

    @staticmethod
    def _create_client(
        project: str | None, location: str | None, api_key: str | None, credentials: Any
    ) -> Any:
        genai = require("google.genai", extra="gcp")
        try:
            if api_key:
                return genai.Client(api_key=api_key)
            return genai.Client(
                vertexai=True, project=project, location=location, credentials=credentials
            )
        except ValueError as exc:
            raise ConfigurationError(
                f"Could not configure the Vertex AI client: {exc} Pass project=... and "
                "location=... (or set GOOGLE_CLOUD_PROJECT / GOOGLE_CLOUD_LOCATION), "
                "or pass api_key=... to use the Gemini Developer API."
            ) from exc
        except Exception as exc:
            if type(exc).__module__.startswith("google.auth"):
                raise _credentials_error(exc) from exc
            raise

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
        """Call ``generate_content`` and return the complete response."""
        contents, config = self._build_request(
            messages, tools, system, temperature, max_tokens, top_p, stop, extra
        )
        with translate_errors(_translate_error):
            response = await self.client.aio.models.generate_content(
                model=self.model, contents=contents, config=config
            )

        text_parts, tool_calls = _parse_parts(response)
        return ChatResponse(
            message=Message.assistant("".join(text_parts), tool_calls),
            stop_reason=_stop_reason(response, bool(tool_calls)),
            usage=_parse_usage(response.usage_metadata),
            model=self.model,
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
        """Call ``generate_content_stream`` and yield events as they arrive."""
        contents, config = self._build_request(
            messages, tools, system, temperature, max_tokens, top_p, stop, extra
        )
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        stop_reason: StopReason = "end_turn"
        usage = Usage()

        with translate_errors(_translate_error):
            chunks = await self.client.aio.models.generate_content_stream(
                model=self.model, contents=contents, config=config
            )
            try:
                async for chunk in chunks:
                    chunk_text, chunk_calls = _parse_parts(chunk)
                    for text in chunk_text:
                        text_parts.append(text)
                        yield StreamEvent(type="text", text=text)
                    for call in chunk_calls:
                        tool_calls.append(call)
                        yield StreamEvent(type="tool_call", tool_call=call)
                    if chunk.usage_metadata is not None:
                        usage = _parse_usage(chunk.usage_metadata)
                    if _has_finish_reason(chunk) or _is_blocked(chunk):
                        stop_reason = _stop_reason(chunk, False)
            finally:
                await close_stream(chunks)

        yield StreamEvent(
            type="done",
            response=ChatResponse(
                message=Message.assistant("".join(text_parts), tool_calls),
                stop_reason=stop_reason_for(stop_reason, bool(tool_calls)),
                usage=usage,
                model=self.model,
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
    ) -> tuple[list[Any], Any]:
        types = self._types
        system_prompt, conversation = split_system(messages, system)
        options: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": first_set(temperature, self.temperature),
            "max_output_tokens": first_set(max_tokens, self.max_tokens),
            "top_p": first_set(top_p, self.top_p),
            "stop_sequences": list(stop) if stop else None,
        }
        options = {key: value for key, value in options.items() if value is not None}
        if tools:
            options["tools"] = [
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=tool.name,
                            description=tool.description,
                            parameters_json_schema=tool.parameters,
                        )
                        for tool in tools
                    ]
                )
            ]
            # Tool execution belongs to the agent loop, never to the SDK.
            options["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(
                disable=True
            )
        options.update(extra)
        try:
            config = types.GenerateContentConfig(**options)
        except ValueError as exc:  # pydantic.ValidationError
            raise InvalidRequestError(
                f"Invalid generation options: {exc}", provider=_PROVIDER
            ) from exc
        return self._to_contents(conversation), config

    def _to_contents(self, messages: Sequence[Message]) -> list[Any]:
        """Convert to Gemini ``Content`` objects.

        Gemini uses the role ``model`` for the assistant and expects function
        responses in a ``user`` turn, matched to their calls by *name*. Tool
        call ids are an anycore-side concept here and are not sent.
        """
        types = self._types
        call_names: dict[str, str] = {}
        contents: list[Any] = []
        for message in messages:
            parts: list[Any] = []
            if message.role == "tool":
                role = "user"
                name = message.name or call_names.get(message.tool_call_id or "", "")
                parts.append(
                    types.Part(
                        function_response=types.FunctionResponse(
                            name=name, response={"result": message.content}
                        )
                    )
                )
            else:
                role = "model" if message.role == "assistant" else "user"
                if message.content:
                    parts.append(types.Part(text=message.content))
                for call in message.tool_calls:
                    call_names[call.id] = call.name
                    signature = call.extra.get(_THOUGHT_SIGNATURE)
                    parts.append(
                        types.Part(
                            function_call=types.FunctionCall(name=call.name, args=call.arguments),
                            thought_signature=base64.b64decode(signature) if signature else None,
                        )
                    )
            if not parts:
                continue
            if contents and contents[-1].role == role:
                contents[-1].parts.extend(parts)
            else:
                contents.append(types.Content(role=role, parts=parts))
        return contents


def _parse_parts(response: Any) -> tuple[list[str], list[ToolCall]]:
    """Extract text fragments and tool calls from a response or stream chunk."""
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    candidates = response.candidates or []
    content = candidates[0].content if candidates else None
    for part in (content.parts if content is not None else None) or []:
        if part.function_call is not None:
            call = part.function_call
            extra: dict[str, Any] = {}
            if part.thought_signature:
                # Gemini requires this opaque blob back on the next turn.
                extra[_THOUGHT_SIGNATURE] = base64.b64encode(part.thought_signature).decode("ascii")
            tool_calls.append(
                ToolCall(
                    id=call.id or new_tool_call_id(),
                    name=call.name or "",
                    arguments=dict(call.args or {}),
                    extra=extra,
                )
            )
        elif part.text and not part.thought:
            text_parts.append(part.text)
    return text_parts, tool_calls


def _has_finish_reason(response: Any) -> bool:
    candidates = response.candidates or []
    return bool(candidates and candidates[0].finish_reason)


def _is_blocked(response: Any) -> bool:
    """No candidates plus prompt feedback means the prompt itself was blocked."""
    return not response.candidates and getattr(response, "prompt_feedback", None) is not None


def _stop_reason(response: Any, has_tool_calls: bool) -> StopReason:
    candidates = response.candidates or []
    if not candidates:
        return "content_filter" if _is_blocked(response) else "other"
    finish = candidates[0].finish_reason
    native = getattr(finish, "name", finish) or "STOP"
    return stop_reason_for(_STOP_REASONS.get(str(native), "other"), has_tool_calls)


def _parse_usage(metadata: Any) -> Usage:
    if metadata is None:
        return Usage()
    # Thinking tokens are billed as output, so they are counted as output.
    output = (metadata.candidates_token_count or 0) + (metadata.thoughts_token_count or 0)
    return Usage(input_tokens=int(metadata.prompt_token_count or 0), output_tokens=int(output))


def _credentials_error(exc: Exception) -> AuthenticationError:
    return AuthenticationError(
        f"Google Cloud credentials are missing or invalid ({exc}). Run "
        "`gcloud auth application-default login`, set GOOGLE_APPLICATION_CREDENTIALS, "
        "or pass api_key=... to use the Gemini Developer API.",
        provider=_PROVIDER,
    )


def _translate_error(exc: Exception) -> ProviderError | None:
    """Map a google-genai / google-auth exception onto the anycore hierarchy."""
    errors = require("google.genai.errors", extra="gcp")

    if isinstance(exc, errors.APIError):
        status = exc.code if isinstance(exc.code, int) else None
        message = f"{exc.status or status}: {exc.message or exc}"
        if status in _ERROR_TYPES:
            error_type = _ERROR_TYPES[status]
        elif status is not None and status >= 500:
            error_type = ProviderUnavailableError
        else:
            error_type = ProviderError
        if error_type is ModelNotFoundError:
            message += " Check the model id and that it is available in your location."
        return error_type(message, provider=_PROVIDER, status_code=status)
    if type(exc).__module__.startswith("google.auth"):
        return _credentials_error(exc)
    if type(exc).__module__.startswith(("httpx", "httpcore", "aiohttp")):
        return ProviderUnavailableError(str(exc) or type(exc).__name__, provider=_PROVIDER)
    return None
