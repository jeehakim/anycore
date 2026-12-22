"""Tool definitions.

A :class:`Tool` is a name, a description, and a JSON Schema for its arguments,
optionally bound to the Python callable that implements it. Providers only read
the schema; agent loops (such as :class:`anycore.adapters.react.ReActAgent`) also
call :meth:`Tool.run`.

The :func:`tool` decorator builds the schema from a plain function's type hints
and docstring::

    @tool
    def get_weather(city: str, unit: Literal["c", "f"] = "c") -> str:
        '''Look up the current weather.

        Args:
            city: City name, e.g. "Seoul".
            unit: Temperature unit.
        '''
        ...
"""

from __future__ import annotations

import asyncio
import contextlib
import enum
import inspect
import re
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Union, get_args, get_origin, get_type_hints, overload

from anycore.core.errors import ToolError

__all__ = ["Tool", "tool"]

_JSON_TYPES: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    type(None): "null",
}


@dataclass(frozen=True, slots=True)
class Tool:
    """A tool the model may call.

    Attributes:
        name: Unique tool name (letters, digits, ``_`` and ``-``).
        description: What the tool does; the model reads this to decide when to call it.
        parameters: JSON Schema (``type: object``) describing the arguments.
        fn: Optional sync or async callable implementing the tool.
    """

    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Any] | None = None

    async def run(self, arguments: Mapping[str, Any]) -> Any:
        """Execute the tool with ``arguments``.

        Async callables are awaited; sync callables run in a worker thread so
        they never block the event loop.

        Raises:
            ToolError: If the tool has no callable attached.
        """
        if self.fn is None:
            raise ToolError(f"Tool '{self.name}' has no callable attached and cannot be run")
        args, kwargs = _bind_arguments(self.fn, arguments)
        if inspect.iscoroutinefunction(self.fn):
            return await self.fn(*args, **kwargs)
        result = await asyncio.to_thread(self.fn, *args, **kwargs)
        if inspect.isawaitable(result):
            return await result
        return result

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Call the underlying function directly, as if it were undecorated."""
        if self.fn is None:
            raise ToolError(f"Tool '{self.name}' has no callable attached and cannot be called")
        return self.fn(*args, **kwargs)


@overload
def tool(fn: Callable[..., Any], /) -> Tool: ...


@overload
def tool(
    *, name: str | None = None, description: str | None = None
) -> Callable[[Callable[..., Any]], Tool]: ...


def tool(
    fn: Callable[..., Any] | None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
) -> Tool | Callable[[Callable[..., Any]], Tool]:
    """Turn a function into a :class:`Tool`.

    Usable bare (``@tool``) or with arguments (``@tool(name="search")``). The
    argument schema comes from type hints, argument descriptions from a
    Google-style ``Args:`` docstring section or ``Annotated[T, "description"]``.

    Args:
        fn: The function to wrap (when used as a bare decorator).
        name: Override the tool name (defaults to the function name).
        description: Override the description (defaults to the docstring summary).
    """

    def build(target: Callable[..., Any]) -> Tool:
        summary, arg_docs = _parse_docstring(inspect.getdoc(target) or "")
        return Tool(
            name=name or target.__name__,
            description=description or summary or target.__name__,
            parameters=_build_schema(target, arg_docs),
            fn=target,
        )

    return build(fn) if fn is not None else build


def _build_schema(fn: Callable[..., Any], arg_docs: Mapping[str, str]) -> dict[str, Any]:
    """Derive a JSON Schema object from ``fn``'s signature."""
    try:
        hints = get_type_hints(fn, include_extras=True)
    except (NameError, TypeError):
        hints = {}

    properties: dict[str, Any] = {}
    required: list[str] = []
    for param in inspect.signature(fn).parameters.values():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD) or param.name in ("self", "cls"):
            continue
        schema = _annotation_to_schema(hints.get(param.name, Any))
        if param.name in arg_docs and "description" not in schema:
            schema["description"] = arg_docs[param.name]
        properties[param.name] = schema
        if param.default is param.empty:
            required.append(param.name)

    result: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        result["required"] = required
    return result


def _bind_arguments(
    fn: Callable[..., Any], arguments: Mapping[str, Any]
) -> tuple[list[Any], dict[str, Any]]:
    """Turn a model's JSON arguments into a call that matches ``fn``'s signature.

    The schema advertises enum *values* and lists positional-only parameters by
    name, so enum members are restored and positional-only parameters are passed
    by position.
    """
    try:
        hints = get_type_hints(fn, include_extras=True)
        parameters = inspect.signature(fn).parameters.values()
    except (NameError, TypeError, ValueError):
        return [], dict(arguments)

    kwargs = {
        name: _coerce(value, hints[name]) if name in hints else value
        for name, value in arguments.items()
    }
    args: list[Any] = []
    for param in parameters:
        if param.kind is not param.POSITIONAL_ONLY or param.name not in kwargs:
            break
        args.append(kwargs.pop(param.name))
    return args, kwargs


def _coerce(value: Any, annotation: Any) -> Any:
    """Convert JSON values back to the enum members the annotation asks for."""
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is Annotated:
        return _coerce(value, args[0])
    if origin is Union or origin is types.UnionType:
        for arg in args:
            coerced = _coerce(value, arg)
            if coerced is not value:
                return coerced
        return value
    if origin in (list, set, frozenset, Sequence) and args and isinstance(value, list):
        return [_coerce(item, args[0]) for item in value]
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        with contextlib.suppress(ValueError):
            return annotation(value)
    return value


def _annotation_to_schema(annotation: Any) -> dict[str, Any]:
    """Map a Python type annotation to a JSON Schema fragment."""
    if annotation is Any or annotation is inspect.Parameter.empty:
        return {}
    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is Annotated:
        schema = _annotation_to_schema(args[0])
        description = next((meta for meta in args[1:] if isinstance(meta, str)), None)
        if description:
            schema["description"] = description
        return schema
    if origin is Literal:
        return {"enum": list(args)}
    if origin is Union or origin is types.UnionType:
        non_null = [arg for arg in args if arg is not type(None)]
        if len(non_null) == 1:
            return _annotation_to_schema(non_null[0])
        return {"anyOf": [_annotation_to_schema(arg) for arg in non_null]}
    if origin in (list, set, frozenset, tuple, Sequence) or annotation in (list, set, tuple):
        schema = {"type": "array"}
        item_types = [arg for arg in args if arg is not Ellipsis]
        # ``tuple[int, str]`` has no single item type; leave its items unconstrained.
        if item_types and all(item == item_types[0] for item in item_types):
            schema["items"] = _annotation_to_schema(item_types[0])
        return schema
    if origin in (dict, Mapping) or annotation is dict:
        return {"type": "object"}
    if isinstance(annotation, type):
        if issubclass(annotation, enum.Enum):
            return {"enum": [member.value for member in annotation]}
        if annotation in _JSON_TYPES:
            return {"type": _JSON_TYPES[annotation]}
    return {}


_ARG_LINE = re.compile(r"^(\*{0,2}\w+)\s*(?:\([^)]*\))?\s*:\s*(.*)$")
_SECTION = re.compile(r"^(Args|Arguments|Parameters|Returns|Raises|Yields|Examples?|Notes?):\s*$")


def _parse_docstring(doc: str) -> tuple[str, dict[str, str]]:
    """Split a Google-style docstring into (summary, {arg: description})."""
    summary_lines: list[str] = []
    arg_docs: dict[str, str] = {}
    section: str | None = None
    current: str | None = None
    arg_indent: int | None = None  # indentation of argument lines; deeper lines continue one

    for raw in doc.splitlines():
        line = raw.strip()
        header = _SECTION.match(line)
        if header:
            section, current, arg_indent = header.group(1), None, None
            continue
        if section is None:
            summary_lines.append(line)
        elif section in ("Args", "Arguments", "Parameters") and line:
            indent = len(raw) - len(raw.lstrip())
            match = _ARG_LINE.match(line)
            if match and indent > 0 and arg_indent in (None, indent):
                arg_indent = indent
                current = match.group(1).lstrip("*")
                arg_docs[current] = match.group(2).strip()
            elif current:
                arg_docs[current] = f"{arg_docs[current]} {line}".strip()

    summary = " ".join(" ".join(summary_lines).split())
    return summary, arg_docs
