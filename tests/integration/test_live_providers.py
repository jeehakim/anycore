"""Integration tests that call the real cloud APIs.

Each provider's tests are skipped unless that provider is configured, so the
suite stays green on machines (and in CI) without credentials:

==========  =====================================================================
Provider    Runs when these are set
==========  =====================================================================
Bedrock     ``BEDROCK_MODEL_ID`` (plus AWS credentials and region)
Azure       ``AZURE_OPENAI_ENDPOINT`` and ``AZURE_OPENAI_DEPLOYMENT``
            (plus ``AZURE_OPENAI_API_KEY`` or an ``az login`` session)
Vertex AI   ``VERTEX_MODEL`` and either ``GOOGLE_CLOUD_PROJECT`` or ``GEMINI_API_KEY``
==========  =====================================================================

Run only these tests with ``pytest -m integration``. They make a handful of
small requests (a few hundred tokens in total per provider).
"""

from __future__ import annotations

import os

import pytest

from anycore import ModelProvider, tool
from anycore.adapters.react import ReActAgent

pytestmark = pytest.mark.integration


def _bedrock() -> ModelProvider:
    if not os.environ.get("BEDROCK_MODEL_ID"):
        pytest.skip("BEDROCK_MODEL_ID is not set")
    from anycore.providers import BedrockProvider

    return BedrockProvider()


def _azure() -> ModelProvider:
    if not (os.environ.get("AZURE_OPENAI_ENDPOINT") and os.environ.get("AZURE_OPENAI_DEPLOYMENT")):
        pytest.skip("AZURE_OPENAI_ENDPOINT / AZURE_OPENAI_DEPLOYMENT are not set")
    from anycore.providers import AzureOpenAIProvider

    return AzureOpenAIProvider()


def _vertex() -> ModelProvider:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not os.environ.get("VERTEX_MODEL") or not (
        api_key or os.environ.get("GOOGLE_CLOUD_PROJECT")
    ):
        pytest.skip("VERTEX_MODEL and GOOGLE_CLOUD_PROJECT (or GEMINI_API_KEY) are not set")
    from anycore.providers import VertexAIProvider

    return VertexAIProvider(api_key=api_key)


@pytest.fixture(params=[_bedrock, _azure, _vertex], ids=["bedrock", "azure", "vertex"])
def live_provider(request: pytest.FixtureRequest) -> ModelProvider:
    provider: ModelProvider = request.param()
    return provider


@tool
def get_secret_number() -> int:
    """Return the secret number. Call this whenever the user asks for the secret number."""
    return 7481


async def test_chat(live_provider: ModelProvider) -> None:
    response = await live_provider.chat(
        "Reply with the single word: pong", system="Follow instructions exactly.", max_tokens=200
    )
    assert "pong" in response.text.lower()
    assert response.stop_reason == "end_turn"
    assert response.usage.input_tokens > 0
    assert response.usage.output_tokens > 0


async def test_stream(live_provider: ModelProvider) -> None:
    events = [
        event
        async for event in live_provider.stream("Count from 1 to 5, digits only.", max_tokens=200)
    ]
    text = "".join(event.text for event in events if event.type == "text")
    assert "3" in text
    assert events[-1].type == "done"
    assert events[-1].response is not None
    assert events[-1].response.text == text


async def test_tool_calling_round_trip(live_provider: ModelProvider) -> None:
    agent = ReActAgent(
        live_provider,
        tools=[get_secret_number],
        system="Use the tool to answer. Reply with just the number.",
        max_tokens=500,
    )
    result = await agent.run("What is the secret number?")
    assert "7481" in result.text.replace(",", "")
    assert result.steps >= 2
