"""Exception hierarchy.

Every error raised by anycore derives from :class:`AnyCoreError`, and every
cloud SDK failure is translated into a :class:`ProviderError` subclass, so agent
code can handle "rate limited" or "bad credentials" once instead of once per cloud.
The original SDK exception is always preserved as ``__cause__``.
"""

from __future__ import annotations

__all__ = [
    "AnyCoreError",
    "AuthenticationError",
    "ConfigurationError",
    "InvalidRequestError",
    "MissingDependencyError",
    "ModelNotFoundError",
    "ProviderError",
    "ProviderUnavailableError",
    "RateLimitError",
    "ToolError",
]


class AnyCoreError(Exception):
    """Base class for all anycore errors."""


class ConfigurationError(AnyCoreError):
    """The runtime or a provider is misconfigured (missing entrypoint, model id, endpoint...)."""


class MissingDependencyError(AnyCoreError, ImportError):
    """An optional dependency is not installed.

    Args:
        package: The importable package that is missing (e.g. ``"boto3"``).
        extra: The anycore extra that provides it (e.g. ``"aws"``).
    """

    def __init__(self, package: str, extra: str) -> None:
        self.package = package
        self.extra = extra
        super().__init__(
            f"'{package}' is required for this feature but is not installed. "
            f"Install it with: pip install 'anycore[{extra}]'"
        )


class ToolError(AnyCoreError):
    """A tool could not be resolved or executed."""


class ProviderError(AnyCoreError):
    """A cloud model provider returned an error.

    Attributes:
        provider: Short provider name (``"bedrock"``, ``"azure_openai"``, ``"vertex_ai"``).
        status_code: HTTP status code reported by the provider, when known.
        retryable: Whether retrying the same request later may succeed.
    """

    retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = None,
    ) -> None:
        self.provider = provider
        self.status_code = status_code
        super().__init__(f"[{provider}] {message}")


class AuthenticationError(ProviderError):
    """Credentials are missing, expired, or not allowed to use the model."""


class RateLimitError(ProviderError):
    """The provider throttled the request or a quota was exhausted."""

    retryable = True


class InvalidRequestError(ProviderError):
    """The provider rejected the request as malformed or unsupported."""


class ModelNotFoundError(ProviderError):
    """The model, deployment, or inference profile does not exist or is not enabled."""


class ProviderUnavailableError(ProviderError):
    """The provider is temporarily unavailable (5xx, timeout, connection failure)."""

    retryable = True
