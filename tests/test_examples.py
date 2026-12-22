"""Smoke tests that run every example end to end against a fake model.

Examples are documentation that people copy, so they must keep working. Each one
is executed with the cloud providers swapped for ``FakeProvider``; this checks
the wiring (runtime, adapters, sessions, streaming), not real model behaviour.
"""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

import anycore.providers
from anycore.testing import FakeProvider

EXAMPLES = Path(__file__).parent.parent / "examples"

# example file -> modules it needs beyond the core
REQUIREMENTS: dict[str, list[str]] = {
    "00_quickstart.py": [],
    "01_bedrock_custom.py": [],
    "02_azure_langgraph.py": ["langgraph", "langchain_core"],
    "03_vertex_strands.py": ["strands"],
    "04_multi_provider_switch.py": [],
    "05_crewai_adapter.py": ["crewai"],
    "06_sqlite_session_store.py": [],
}


def test_every_example_is_covered() -> None:
    assert sorted(path.name for path in EXAMPLES.glob("*.py")) == sorted(REQUIREMENTS)


@pytest.fixture
def fake_cloud(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace every cloud provider with a fake that answers without tool calls."""

    def fake(*args: Any, **kwargs: Any) -> FakeProvider:
        return FakeProvider(["A fake answer."])

    for name in ("BedrockProvider", "AzureOpenAIProvider", "VertexAIProvider", "get_provider"):
        monkeypatch.setattr(anycore.providers, name, fake)


@pytest.mark.parametrize("example", sorted(REQUIREMENTS))
async def test_example_runs(
    example: str,
    fake_cloud: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for module in REQUIREMENTS[example]:
        pytest.importorskip(module)
    monkeypatch.chdir(tmp_path)

    namespace = runpy.run_path(str(EXAMPLES / example), run_name="example")
    try:
        await namespace["main"]()
    finally:
        (EXAMPLES / "sessions.sqlite3").unlink(missing_ok=True)

    output = capsys.readouterr().out
    assert output.strip(), "the example printed nothing"
    assert "Traceback" not in output


async def test_readme_demo_agent_streams_a_tool_call_and_an_answer() -> None:
    """The agent recorded in docs/demo.gif (see docs/demo/record.py)."""
    namespace = runpy.run_path(str(EXAMPLES.parent / "docs" / "demo" / "agent.py"))

    chunks = [chunk async for chunk in namespace["app"].stream({"prompt": "What should I wear?"})]
    assert chunks[0] == "[tool] get_weather({'city': 'Seoul'})"
    assert "".join(chunks[1:]) == "It is sunny and 24°C in Seoul. Pack light."
