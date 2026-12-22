"""Tests for Tool and the @tool decorator."""

from __future__ import annotations

import enum
from typing import Annotated, Literal

import pytest

from anycore import Tool, ToolError, tool


class Color(enum.Enum):
    RED = "red"
    BLUE = "blue"


def test_schema_is_inferred_from_type_hints_and_docstring() -> None:
    @tool
    def get_weather(city: str, days: int = 1, unit: Literal["c", "f"] = "c") -> str:
        """Look up the weather forecast.

        Args:
            city: City name, e.g. "Seoul".
            days: Number of days
                to forecast.
            unit: Temperature unit.

        Returns:
            A short forecast.
        """
        return f"{city}:{days}:{unit}"

    assert get_weather.name == "get_weather"
    assert get_weather.description == "Look up the weather forecast."
    assert get_weather.parameters == {
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": 'City name, e.g. "Seoul".'},
            "days": {"type": "integer", "description": "Number of days to forecast."},
            "unit": {"enum": ["c", "f"], "description": "Temperature unit."},
        },
        "required": ["city"],
    }


def test_schema_supports_containers_optionals_enums_and_annotated() -> None:
    @tool
    def search(
        tags: list[str],
        color: Color,
        limit: int | None = None,
        filters: dict[str, str] | None = None,
        query: Annotated[str, "Free-text query"] = "",
    ) -> list[str]:
        """Search things."""
        return tags

    properties = search.parameters["properties"]
    assert properties["tags"] == {"type": "array", "items": {"type": "string"}}
    assert properties["color"] == {"enum": ["red", "blue"]}
    assert properties["limit"] == {"type": "integer"}
    assert properties["filters"] == {"type": "object"}
    assert properties["query"] == {"type": "string", "description": "Free-text query"}
    assert search.parameters["required"] == ["tags", "color"]


def test_decorator_accepts_overrides() -> None:
    @tool(name="lookup", description="Find a record.")
    def find(record_id: str) -> str:
        return record_id

    assert (find.name, find.description) == ("lookup", "Find a record.")


def test_decorated_function_is_still_callable() -> None:
    @tool
    def add(a: int, b: int) -> int:
        """Add."""
        return a + b

    assert add(2, 3) == 5


async def test_run_supports_sync_and_async_functions() -> None:
    @tool
    def sync_tool(x: int) -> int:
        """Double."""
        return x * 2

    @tool
    async def async_tool(x: int) -> int:
        """Triple."""
        return x * 3

    assert await sync_tool.run({"x": 2}) == 4
    assert await async_tool.run({"x": 2}) == 6


async def test_tool_without_callable_cannot_run() -> None:
    schema_only = Tool(name="noop", description="", parameters={"type": "object"})
    with pytest.raises(ToolError, match="no callable"):
        await schema_only.run({})
    with pytest.raises(ToolError, match="no callable"):
        schema_only()


async def test_run_restores_enum_members_from_their_values() -> None:
    @tool
    def paint(color: Color, extras: list[Color] | None = None) -> str:
        """Paint."""
        return f"{color.name}+{[extra.name for extra in extras or []]}"

    assert await paint.run({"color": "red", "extras": ["blue"]}) == "RED+['BLUE']"
    assert await paint.run({"color": "blue"}) == "BLUE+[]"


async def test_run_passes_positional_only_parameters_by_position() -> None:
    @tool
    def subtract(a: int, b: int, /, scale: int = 1) -> int:
        """Subtract."""
        return (a - b) * scale

    assert subtract.parameters["required"] == ["a", "b"]
    assert await subtract.run({"b": 1, "a": 5, "scale": 2}) == 8


def test_docstring_continuation_lines_may_contain_colons() -> None:
    @tool
    def fetch(url: str, retries: int = 0) -> str:
        """Fetch a page.

        Args:
            url: The address. Example:
                https://example.com/a: with a colon
            retries: How many times to retry.
        """
        return url

    properties = fetch.parameters["properties"]
    assert properties["url"]["description"] == (
        "The address. Example: https://example.com/a: with a colon"
    )
    assert properties["retries"]["description"] == "How many times to retry."
    assert set(properties) == {"url", "retries"}


def test_mixed_tuples_do_not_claim_a_single_item_type() -> None:
    @tool
    def place(point: tuple[int, str], same: tuple[int, int], many: tuple[float, ...]) -> None:
        """Place."""

    properties = place.parameters["properties"]
    assert properties["point"] == {"type": "array"}
    assert properties["same"] == {"type": "array", "items": {"type": "integer"}}
    assert properties["many"] == {"type": "array", "items": {"type": "number"}}
