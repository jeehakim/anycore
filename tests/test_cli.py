"""Tests for the command-line interface."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from anycore.cli import main

AGENT_MODULE = textwrap.dedent(
    """
    from anycore import AnyCore
    from anycore.testing import FakeProvider

    app = AnyCore(model=FakeProvider())
    not_a_runtime = object()

    @app.entrypoint
    async def handler(payload, context):
        async for event in context.model.stream(payload["prompt"]):
            if event.type == "text":
                yield event.text
    """
)


@pytest.fixture
def agent_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    (tmp_path / "cli_demo_agent.py").write_text(AGENT_MODULE)
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    return "cli_demo_agent"


def test_invoke_prints_the_result(agent_module: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["invoke", f"{agent_module}:app", '{"prompt": "hello"}']) == 0
    assert capsys.readouterr().out.strip() == "echo: hello"


def test_invoke_stream_prints_chunks(agent_module: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["invoke", agent_module, '{"prompt": "a b"}', "--stream"]) == 0
    assert capsys.readouterr().out.strip() == "echo: a b"


def test_unknown_module_is_a_clean_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["invoke", "definitely_not_a_module:app"]) == 1
    assert "Cannot import" in capsys.readouterr().err


def test_non_runtime_target_is_a_clean_error(
    agent_module: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["invoke", f"{agent_module}:not_a_runtime"]) == 1
    assert "is not an AnyCore runtime" in capsys.readouterr().err


def test_invalid_json_payload_is_a_clean_error(
    agent_module: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["invoke", agent_module, "{oops"]) == 1
    assert "error:" in capsys.readouterr().err


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.startswith("anycore ")
