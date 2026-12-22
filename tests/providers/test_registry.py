"""Tests for lazy provider exports and the get_provider factory."""

from __future__ import annotations

import subprocess
import sys
from unittest.mock import MagicMock

import pytest

import anycore
from anycore import ConfigurationError
from anycore.providers import get_provider


def test_importing_anycore_does_not_import_any_cloud_sdk() -> None:
    """The core must stay importable (and fast) with no optional dependency loaded."""
    code = (
        "import sys, anycore, anycore.providers, anycore.adapters, anycore.testing\n"
        "heavy = {'boto3', 'openai', 'google.genai', 'fastapi', 'langchain_core', 'strands', "
        "'crewai', 'pydantic'}\n"
        "print(sorted(heavy & set(sys.modules)))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


def test_provider_classes_are_exported_lazily() -> None:
    pytest.importorskip("boto3")
    from anycore.providers.bedrock import BedrockProvider

    assert anycore.BedrockProvider is BedrockProvider
    assert anycore.providers.BedrockProvider is BedrockProvider
    with pytest.raises(AttributeError):
        _ = anycore.NoSuchProvider


@pytest.mark.parametrize(
    ("spec", "module", "class_name", "model_attribute", "model"),
    [
        (
            "bedrock:us.anthropic.claude-v1:0",
            "boto3",
            "BedrockProvider",
            "model_id",
            "us.anthropic.claude-v1:0",
        ),
        ("aws:some-model", "boto3", "BedrockProvider", "model_id", "some-model"),
        ("azure:my-deployment", "openai", "AzureOpenAIProvider", "model", "my-deployment"),
        ("Azure-OpenAI:my-deployment", "openai", "AzureOpenAIProvider", "model", "my-deployment"),
        ("vertex:gemini-test", "google.genai", "VertexAIProvider", "model", "gemini-test"),
        ("gemini:gemini-test", "google.genai", "VertexAIProvider", "model", "gemini-test"),
    ],
)
def test_get_provider_resolves_names_and_models(
    spec: str, module: str, class_name: str, model_attribute: str, model: str
) -> None:
    pytest.importorskip(module)
    provider = get_provider(spec, client=MagicMock())
    assert type(provider).__name__ == class_name
    assert getattr(provider, model_attribute) == model


def test_get_provider_reads_the_model_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("boto3")
    monkeypatch.setenv("BEDROCK_MODEL_ID", "from-env")
    assert get_provider("bedrock", client=MagicMock()).model_id == "from-env"  # type: ignore[attr-defined]


def test_get_provider_rejects_unknown_names() -> None:
    with pytest.raises(ConfigurationError, match="Unknown provider 'watsonx'"):
        get_provider("watsonx:granite")
