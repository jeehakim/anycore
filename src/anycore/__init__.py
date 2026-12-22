"""anycore: one agent runtime core for any cloud and any framework.

Write your agent once, with the framework you like, and run it on AWS Bedrock,
Azure OpenAI or Google Vertex AI by changing a single line::

    from anycore import AnyCore
    from anycore.providers import BedrockProvider

    app = AnyCore(model=BedrockProvider(model_id="global.anthropic.claude-sonnet-5"))

    @app.entrypoint
    async def agent(payload, context):
        reply = await context.model.chat(payload["prompt"])
        return {"result": reply.text}

The core has no required dependencies. Cloud SDKs and frameworks are optional
extras (``anycore[aws]``, ``anycore[azure]``, ``anycore[gcp]``, ...), and
provider classes are imported lazily so you only need what you use.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from anycore.core.context import Context
from anycore.core.errors import (
    AnyCoreError,
    AuthenticationError,
    ConfigurationError,
    InvalidRequestError,
    MissingDependencyError,
    ModelNotFoundError,
    ProviderError,
    ProviderUnavailableError,
    RateLimitError,
    ToolError,
)
from anycore.core.model import ModelProvider
from anycore.core.runtime import AnyCore
from anycore.core.session import InMemorySessionStore, Session, SessionStore
from anycore.core.tools import Tool, tool
from anycore.core.types import ChatResponse, Message, StreamEvent, ToolCall, Usage

if TYPE_CHECKING:
    from anycore.providers import (
        AzureOpenAIProvider,
        BedrockProvider,
        VertexAIProvider,
        get_provider,
    )

__version__ = "0.1.0"

__all__ = [
    "AnyCore",
    "AnyCoreError",
    "AuthenticationError",
    "AzureOpenAIProvider",
    "BedrockProvider",
    "ChatResponse",
    "ConfigurationError",
    "Context",
    "InMemorySessionStore",
    "InvalidRequestError",
    "Message",
    "MissingDependencyError",
    "ModelNotFoundError",
    "ModelProvider",
    "ProviderError",
    "ProviderUnavailableError",
    "RateLimitError",
    "Session",
    "SessionStore",
    "StreamEvent",
    "Tool",
    "ToolCall",
    "ToolError",
    "Usage",
    "VertexAIProvider",
    "__version__",
    "get_provider",
    "tool",
]

_LAZY_PROVIDER_EXPORTS = frozenset(
    {"AzureOpenAIProvider", "BedrockProvider", "VertexAIProvider", "get_provider"}
)


def __getattr__(name: str) -> Any:
    """Resolve provider classes on first access so no cloud SDK is imported eagerly."""
    if name in _LAZY_PROVIDER_EXPORTS:
        from anycore import providers

        return getattr(providers, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
