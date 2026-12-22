"""Shared fixtures."""

from __future__ import annotations

import os

import pytest

from anycore import AnyCore
from anycore.testing import FakeProvider

# Keep framework telemetry quiet and offline during tests.
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")


@pytest.fixture
def provider() -> FakeProvider:
    """A fake provider that echoes the last user message."""
    return FakeProvider()


@pytest.fixture
def app(provider: FakeProvider) -> AnyCore:
    """A runtime wired to the echoing fake provider, with no entrypoint yet."""
    return AnyCore(model=provider, name="test-agent")
