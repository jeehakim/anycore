"""Built-in cloud model providers.

Provider classes are imported lazily, so ``import anycore.providers`` never
requires a cloud SDK you have not installed::

    from anycore.providers import BedrockProvider       # needs anycore[aws]
    from anycore.providers import AzureOpenAIProvider   # needs anycore[azure]
    from anycore.providers import VertexAIProvider      # needs anycore[gcp]

Use :func:`get_provider` to choose a provider from configuration at runtime.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from anycore.core.errors import ConfigurationError
from anycore.core.model import ModelProvider

if TYPE_CHECKING:
    from anycore.providers.azure_openai import AzureOpenAIProvider
    from anycore.providers.bedrock import BedrockProvider
    from anycore.providers.vertex_ai import VertexAIProvider

__all__ = ["AzureOpenAIProvider", "BedrockProvider", "VertexAIProvider", "get_provider"]

# class name -> (module, name of the constructor argument that takes the model)
_PROVIDERS: dict[str, tuple[str, str]] = {
    "BedrockProvider": ("anycore.providers.bedrock", "model_id"),
    "AzureOpenAIProvider": ("anycore.providers.azure_openai", "model"),
    "VertexAIProvider": ("anycore.providers.vertex_ai", "model"),
}

_ALIASES: dict[str, str] = {
    "bedrock": "BedrockProvider",
    "aws": "BedrockProvider",
    "azure": "AzureOpenAIProvider",
    "azure_openai": "AzureOpenAIProvider",
    "vertex": "VertexAIProvider",
    "vertex_ai": "VertexAIProvider",
    "gcp": "VertexAIProvider",
    "gemini": "VertexAIProvider",
}


def get_provider(spec: str, **options: Any) -> ModelProvider:
    """Create a provider from a short name, optionally with a model.

    Handy for switching clouds from configuration instead of code::

        get_provider("bedrock")                                    # model from BEDROCK_MODEL_ID
        get_provider("azure:my-gpt-deployment")
        get_provider("vertex:gemini-3.5-flash", location="global")
        get_provider(os.environ["AGENT_PROVIDER"])

    Args:
        spec: ``"<provider>"`` or ``"<provider>:<model>"``. Providers are
            ``bedrock`` (``aws``), ``azure`` (``azure_openai``) and ``vertex``
            (``vertex_ai``, ``gcp``, ``gemini``).
        **options: Keyword arguments for the provider's constructor.

    Raises:
        ConfigurationError: If the provider name is unknown.
    """
    name, _, model = spec.partition(":")
    class_name = _ALIASES.get(name.strip().lower().replace("-", "_"))
    if class_name is None:
        known = ", ".join(sorted(_ALIASES))
        raise ConfigurationError(f"Unknown provider '{name}'. Choose one of: {known}.")
    module, model_argument = _PROVIDERS[class_name]
    if model:
        options.setdefault(model_argument, model)
    provider: ModelProvider = getattr(importlib.import_module(module), class_name)(**options)
    return provider


def __getattr__(name: str) -> Any:
    if name in _PROVIDERS:
        return getattr(importlib.import_module(_PROVIDERS[name][0]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
