"""Command-line interface.

``anycore serve my_agent:app``
    Serve a runtime over HTTP (``POST /invocations``, ``GET /ping``).

``anycore invoke my_agent:app '{"prompt": "Hello"}'``
    Invoke a runtime once and print the result; add ``--stream`` to print
    chunks as they arrive.

The target is ``module:attribute``; the attribute defaults to ``app``.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import sys
from collections.abc import Sequence
from typing import Any

from anycore import __version__
from anycore.core.errors import AnyCoreError, ConfigurationError
from anycore.core.runtime import AnyCore

__all__ = ["main"]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``anycore`` command and return a process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        runtime = _load_runtime(args.target)
        if args.command == "serve":
            runtime.run(host=args.host, port=args.port)
        else:
            asyncio.run(_invoke(runtime, args))
    except (AnyCoreError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="anycore", description="Run agents built with the anycore runtime."
    )
    parser.add_argument("--version", action="version", version=f"anycore {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="serve a runtime over HTTP")
    serve.add_argument("target", help="runtime to serve, as module:attribute (e.g. my_agent:app)")
    serve.add_argument(
        "--host", default="127.0.0.1", help="interface to bind (default: %(default)s)"
    )
    serve.add_argument("--port", type=int, default=8080, help="port to bind (default: %(default)s)")

    invoke = commands.add_parser("invoke", help="invoke a runtime once and print the result")
    invoke.add_argument("target", help="runtime to invoke, as module:attribute")
    invoke.add_argument("payload", nargs="?", default="null", help="JSON payload (default: null)")
    invoke.add_argument("--session-id", help="conversation to continue")
    invoke.add_argument("--stream", action="store_true", help="print chunks as they arrive")
    return parser


def _load_runtime(target: str) -> AnyCore:
    """Import ``module:attribute`` (resolved from the current directory) and return the runtime."""
    module_name, _, attribute = target.partition(":")
    sys.path.insert(0, "")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ConfigurationError(f"Cannot import '{module_name}': {exc}") from exc
    runtime = getattr(module, attribute or "app", None)
    if not isinstance(runtime, AnyCore):
        raise ConfigurationError(
            f"'{target}' is not an AnyCore runtime. Expected module:attribute, e.g. my_agent:app."
        )
    return runtime


async def _invoke(runtime: AnyCore, args: argparse.Namespace) -> None:
    payload = json.loads(args.payload)
    if args.stream:
        async for chunk in runtime.stream(payload, session_id=args.session_id):
            print(chunk if isinstance(chunk, str) else _to_json(chunk), end="", flush=True)
            if not isinstance(chunk, str):
                print()
        print()
    else:
        result = await runtime.invoke(payload, session_id=args.session_id)
        print(result if isinstance(result, str) else _to_json(result))


def _to_json(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, default=str)


if __name__ == "__main__":
    raise SystemExit(main())
