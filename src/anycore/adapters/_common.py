"""Helpers shared by the framework adapters."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from anycore.core.tools import Tool


def tool_from_openai_schema(schema: Mapping[str, Any]) -> Tool:
    """Convert an OpenAI-style function tool dict to a (non-executable) ``Tool``.

    Most frameworks describe tools to their model layer in this shape:
    ``{"type": "function", "function": {"name", "description", "parameters"}}``.
    """
    function = schema.get("function", schema)
    return Tool(
        name=function["name"],
        description=function.get("description") or "",
        parameters=function.get("parameters") or {"type": "object", "properties": {}},
    )
