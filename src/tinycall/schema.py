"""Read functions from a Python file, or from a JSON file with OpenAI tool definitions.

Inside tinycall an argument is always a plain value: a string, number, truth value or list. Members
of an Enum, dates and times become Python objects only when a function is really called.
"""

from __future__ import annotations

import enum
import importlib.util
import inspect
import json
import re
import sys
import types
import typing
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, time
from pathlib import Path
from typing import Any, Union

from tinycall import dates

SUPPORTED = (
    "str, int, float, bool, date, time, Literal, Enum, a list of these, or one of them | None"
)


class SchemaError(ValueError):
    """A function that tinycall cannot learn, with the reason in one sentence."""


@dataclass(frozen=True)
class Choice:
    """One of a few fixed values: a bool, a Literal or an Enum."""

    values: tuple[str | int, ...]
    enum: type[enum.Enum] | None = field(default=None, compare=False)

    def accepts(self, value: Any) -> bool:
        return any(value == v and type(value) is type(v) for v in self.values)

    def to_python(self, value: Any) -> Any:
        return self.enum(value) if self.enum else value

    def to_json(self) -> dict[str, Any]:
        if self.values == (True, False):
            return {"type": "boolean"}
        kind = "string" if isinstance(self.values[0], str) else "integer"
        return {"type": kind, "enum": list(self.values)}

    def __str__(self) -> str:
        return "one of " + ", ".join(map(repr, self.values))


@dataclass(frozen=True)
class Number:
    """An int or a float, between two bounds if there are any."""

    whole: bool
    low: float | None = None
    high: float | None = None

    def accepts(self, value: Any) -> bool:
        return (
            type(value) in ((int,) if self.whole else (int, float))
            and (self.low is None or value >= self.low)
            and (self.high is None or value <= self.high)
        )

    def to_python(self, value: Any) -> int | float:
        return int(value) if self.whole else float(value)

    def to_json(self) -> dict[str, Any]:
        bounds = {"minimum": self.low, "maximum": self.high}
        return {
            "type": "integer" if self.whole else "number",
            **{key: bound for key, bound in bounds.items() if bound is not None},
        }

    def __str__(self) -> str:
        name = "a whole number" if self.whole else "a number"
        if self.low is not None and self.high is not None:
            return f"{name} from {self.low} to {self.high}"
        if self.low is not None:
            return f"{name}, at least {self.low}"
        return name if self.high is None else f"{name}, at most {self.high}"


@dataclass(frozen=True)
class Text:
    """Free text. The model copies it from the request."""

    def accepts(self, value: Any) -> bool:
        return isinstance(value, str) and bool(value.strip())

    def to_python(self, value: str) -> str:
        return value

    def to_json(self) -> dict[str, Any]:
        return {"type": "string"}

    def __str__(self) -> str:
        return "some text"


@dataclass(frozen=True)
class Date:
    """A day, written the way people say it. See dates.py."""

    def accepts(self, value: Any) -> bool:
        return isinstance(value, str) and dates.is_date(value)

    def to_python(self, value: str) -> date:
        return dates.resolve(value, date.today())

    def to_json(self) -> dict[str, Any]:
        return {"type": "string", "format": "date", "examples": ["2027-03-31"]}

    def __str__(self) -> str:
        return "a date like '+1', 'friday', '03-31' or '2027-03-31'"


@dataclass(frozen=True)
class Time:
    """A time of day such as 18:30."""

    def accepts(self, value: Any) -> bool:
        return (
            isinstance(value, str) and re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", value) is not None
        )

    def to_python(self, value: str) -> time:
        return time.fromisoformat(value)

    def to_json(self) -> dict[str, Any]:
        return {"type": "string", "format": "time", "examples": ["18:30"]}

    def __str__(self) -> str:
        return "a time like '18:30'"


@dataclass(frozen=True)
class ListOf:
    """One or more values of the same kind."""

    item: Choice | Number | Text

    def accepts(self, value: Any) -> bool:
        return isinstance(value, list) and bool(value) and all(map(self.item.accepts, value))

    def to_python(self, value: list[Any]) -> list[Any]:
        return [self.item.to_python(item) for item in value]

    def to_json(self) -> dict[str, Any]:
        return {"type": "array", "items": self.item.to_json()}

    def __str__(self) -> str:
        return f"a list, each item {self.item}"


Type = Choice | Number | Text | Date | Time | ListOf


@dataclass(frozen=True)
class Param:
    name: str
    type: Type
    required: bool = True
    default: Any = None
    description: str = ""


@dataclass(frozen=True)
class Function:
    name: str
    params: tuple[Param, ...] = ()
    description: str = ""
    run: Callable[..., Any] | None = field(default=None, compare=False, repr=False)

    def param(self, name: str) -> Param | None:
        return next((p for p in self.params if p.name == name), None)

    def to_json(self) -> dict[str, Any]:
        """The definition as an OpenAI tool."""
        properties = {}
        for param in self.params:
            properties[param.name] = param.type.to_json()
            if param.description:
                properties[param.name]["description"] = param.description
            if param.default is not None:
                properties[param.name]["default"] = param.default
        parameters = {
            "type": "object",
            "properties": properties,
            "required": [p.name for p in self.params if p.required],
        }
        function = {"name": self.name, "description": self.description, "parameters": parameters}
        return {"type": "function", "function": function}


def load_functions(path: str | Path) -> list[Function]:
    """The public functions of a .py file, or the tools in a .json file."""
    path = Path(path)
    if not path.is_file():
        raise SchemaError(f"there is no file {path}")
    if path.suffix == ".json":
        try:
            tools = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as error:
            raise SchemaError(f"{path.name} is not valid JSON: {error}") from error
        return from_json(tools, path.name)
    if path.suffix != ".py":
        raise SchemaError(f"{path.name} is neither a .py nor a .json file")
    module = _import(path)
    names = getattr(module, "__all__", None) or [n for n in vars(module) if not n.startswith("_")]
    found = [vars(module)[name] for name in names if name in vars(module)]
    own = [f for f in found if inspect.isfunction(f) and f.__module__ == module.__name__]
    if not own:
        raise SchemaError(f"{path.name} has no public functions")
    return [from_python(function) for function in own]


def _import(path: Path) -> types.ModuleType:
    # A prefix keeps a file called git.py from replacing a package called git.
    name = f"_tinycall_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    folder = str(path.resolve().parent)
    if folder not in sys.path:  # so that the file can import its neighbours
        sys.path.append(folder)
    try:
        spec.loader.exec_module(module)
    except Exception as error:
        raise SchemaError(f"cannot import {path.name}: {type(error).__name__}: {error}") from error
    return module


def from_python(function: Callable[..., Any]) -> Function:
    """Read one function: its name, docstring, and the types and defaults of its arguments."""
    name = function.__name__
    try:
        hints = typing.get_type_hints(function, include_extras=True)
    except Exception as error:
        raise SchemaError(f"{name}: cannot read the types: {error}") from error
    summary, notes = _read_docstring(inspect.getdoc(function) or "")
    params = []
    for param in inspect.signature(function).parameters.values():
        where = f"{name}({param.name})"
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD, param.POSITIONAL_ONLY):
            raise SchemaError(f"{where}: only ordinary named arguments are supported")
        if param.name not in hints:
            raise SchemaError(f"{where} has no type. Write for example {param.name}: str")
        kind, optional, note = _read_type(hints[param.name], where)
        given = param.default is not param.empty
        default = _plain(param.default) if given else None
        if default is not None and not kind.accepts(default):
            raise SchemaError(f"{where}: the default {param.default!r} is not {kind}")
        required = not given and not optional
        note = note or notes.get(param.name, "")
        params.append(Param(param.name, kind, required, default, note))
    return Function(name, tuple(params), summary, function)


def _plain(value: Any) -> Any:
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value] or None
    if isinstance(value, time):
        return value.strftime("%H:%M")
    return value.isoformat() if isinstance(value, date) else value


def _read_type(hint: Any, where: str) -> tuple[Type, bool, str]:
    """An annotation -> the type, whether None is allowed too, and a description."""
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if origin is typing.Annotated:
        kind, optional, note = _read_type(args[0], where)
        for extra in _flatten(args[1:]):
            if isinstance(extra, str):
                note = extra
            elif isinstance(kind, Number):
                kind = _with_bounds(kind, extra, where)
        return kind, optional, note
    if origin in (Union, types.UnionType):
        inner = [arg for arg in args if arg is not type(None)]
        if len(inner) == 1:
            kind, _, note = _read_type(inner[0], where)
            return kind, True, note
    if origin is typing.Literal:
        return _choice(args, where), False, ""
    if origin is list and len(args) == 1:
        item, optional, note = _read_type(args[0], where)
        if not optional and isinstance(item, (Choice, Number, Text)):
            return ListOf(item), False, note
    if isinstance(hint, type) and issubclass(hint, enum.Enum):
        choice = _choice(tuple(member.value for member in hint), where)
        return Choice(choice.values, hint), False, ""
    plain = {
        str: Text(),
        bool: Choice((True, False)),
        int: Number(whole=True),
        float: Number(whole=False),
        date: Date(),
        time: Time(),
    }
    if hint in plain:
        return plain[hint], False, ""
    name = getattr(hint, "__name__", None) if isinstance(hint, type) and not args else str(hint)
    raise SchemaError(f"{where}: {name} is not supported. Use {SUPPORTED}")


def _choice(values: tuple[Any, ...], where: str) -> Choice:
    if values and all(isinstance(v, str) for v in values):
        return Choice(tuple(dict.fromkeys(values)))
    if values and all(type(v) is int for v in values):
        return Choice(tuple(dict.fromkeys(values)))
    raise SchemaError(f"{where}: the fixed values have to be all strings or all whole numbers")


def _flatten(extras: tuple[Any, ...]) -> list[Any]:
    """pydantic.Field keeps its limits in a list called metadata, next to a description."""
    flat: list[Any] = []
    for extra in extras:
        description = getattr(extra, "description", None)
        flat += [description] if isinstance(description, str) else []
        flat += extra.metadata if isinstance(getattr(extra, "metadata", None), list) else [extra]
    return flat


def _with_bounds(kind: Number, extra: Any, where: str) -> Number:
    """Take limits from range(0, 101), or from anything with ge, gt, le or lt."""
    low, high = kind.low, kind.high
    if isinstance(extra, range):
        if extra.step != 1 or not extra:
            raise SchemaError(f"{where}: {extra} has to count up in steps of one")
        low, high = extra.start, extra.stop - 1
    ge, gt, le, lt = (getattr(extra, key, None) for key in ("ge", "gt", "le", "lt"))
    if (gt is not None or lt is not None) and not kind.whole:
        raise SchemaError(f"{where}: for a float use ge and le instead of gt and lt")
    low = ge if ge is not None else gt + 1 if gt is not None else low
    high = le if le is not None else lt - 1 if lt is not None else high
    if low is not None and high is not None and low > high:
        raise SchemaError(f"{where}: there is no number from {low} to {high}")
    return Number(kind.whole, low, high)


def _read_docstring(text: str) -> tuple[str, dict[str, str]]:
    """The first paragraph, and what an ``Args:`` section or ``:param x:`` lines say."""
    summary = " ".join(text.split("\n\n")[0].split())
    notes = dict(re.findall(r"^:param (?:\w+ )?(\w+): *(.+)$", text, re.MULTILINE))
    section = re.search(r"^(?:Args|Arguments|Parameters):\n((?:[ \t]+.*\n?)+)", text, re.MULTILINE)
    if section:
        lines = re.findall(r"^[ \t]+(\w+)(?: *\([^)]*\))?: *(.+)$", section[1], re.MULTILINE)
        notes.update(lines)
    if re.match(r"(Args|Arguments|Parameters):|:param ", summary):
        summary = ""
    return summary, {name: note.strip() for name, note in notes.items()}


def from_json(tools: Any, source: str = "tools") -> list[Function]:
    """Read OpenAI tool definitions, for functions that are not written in Python."""
    if isinstance(tools, dict):
        tools = tools.get("tools")
    if not isinstance(tools, list) or not tools:
        raise SchemaError(f"{source} should be a list of tool definitions")
    functions = []
    for tool in tools:
        spec = tool.get("function", tool) if isinstance(tool, dict) else None
        if not isinstance(spec, dict) or not isinstance(spec.get("name"), str):
            raise SchemaError(f"{source}: a tool needs a function with a name")
        parameters = spec.get("parameters") or {}
        required = parameters.get("required", [])
        params = []
        for name, schema in (parameters.get("properties") or {}).items():
            kind, optional = _read_schema(schema, f"{spec['name']}({name})")
            note, default = schema.get("description", ""), schema.get("default")
            params.append(Param(name, kind, name in required and not optional, default, note))
        functions.append(Function(spec["name"], tuple(params), spec.get("description", "")))
    return functions


def _read_schema(schema: dict[str, Any], where: str) -> tuple[Type, bool]:
    options = schema.get("anyOf") or schema.get("oneOf")
    if options and len(rest := [o for o in options if o.get("type") != "null"]) == 1:
        kind, _ = _read_schema(rest[0], where)
        return kind, len(options) > 1
    name = schema.get("type")
    if isinstance(name, list) and "null" in name and len(name) == 2:
        kind, _ = _read_schema({**schema, "type": next(n for n in name if n != "null")}, where)
        return kind, True
    if values := [v for v in schema.get("enum", []) if v is not None]:
        return _choice(tuple(values), where), None in schema["enum"]
    if name == "string":
        return {"date": Date(), "time": Time()}.get(schema.get("format", ""), Text()), False
    if name == "boolean":
        return Choice((True, False)), False
    if name in ("integer", "number"):
        number = Number(name == "integer", schema.get("minimum"), schema.get("maximum"))
        return number, False
    if name == "array" and isinstance(schema.get("items"), dict):
        item, optional = _read_schema(schema["items"], where)
        if not optional and isinstance(item, (Choice, Number, Text)):
            return ListOf(item), False
    raise SchemaError(f"{where}: this JSON type is not supported: {json.dumps(schema)[:80]}")
