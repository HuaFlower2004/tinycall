"""A call: the name of a function and its arguments. Read, write, check, compare and run it."""

from __future__ import annotations

import ast
import inspect
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from tinycall import dates
from tinycall.schema import Date, Function, ListOf, Text
from tinycall.words import stands_in

NO_CALL = "no_call"


@dataclass(frozen=True)
class Call:
    """What a request asks for. ``call()`` runs your function.

    ``given`` is what the model said: one entry per argument that the request is about, with ``...``
    for a required one that the request leaves open, and dates as ``+1`` or ``friday``.
    """

    name: str
    given: dict[str, Any] = field(default_factory=dict)
    function: Function | None = field(default=None, compare=False, repr=False)

    @property
    def arguments(self) -> dict[str, Any]:
        """Plain values, ready for JSON. Dates are looked up in the calendar."""
        return {name: self._plain(name) for name in self.given if self.given[name] is not ...}

    @property
    def missing(self) -> list[str]:
        """Required arguments that the request does not mention. Ask for them."""
        return [name for name, value in self.given.items() if value is ...]

    def _plain(self, name: str) -> Any:
        param = self.function.param(name) if self.function else None
        value = self.given[name]
        if param and isinstance(param.type, Date) and value is not ...:
            return param.type.to_python(value).isoformat()
        return value

    def __call__(self) -> Any:
        if self.function is None or self.function.run is None:
            raise RuntimeError(f"{self.name} is not connected to a Python function")
        if self.missing:
            raise ValueError(f"{self.name} still needs {', '.join(self.missing)}")
        signature = inspect.signature(self.function.run).parameters
        arguments = {}
        for param in self.function.params:
            if param.name in self.given:
                arguments[param.name] = param.type.to_python(self.given[param.name])
            elif signature[param.name].default is inspect.Parameter.empty:
                arguments[param.name] = None  # `x: int | None` without a default
        return self.function.run(**arguments)

    def __str__(self) -> str:
        return write([Call(self.name, {n: self._plain(n) for n in self.given})], quote='"')


def write(calls: Iterable[Call], quote: str = "'") -> str:
    """``set_light(room='hall', on=False); stop_music()``, or ``no_call`` if there are none."""

    def show(value: Any) -> str:
        if value is ...:
            return "..."
        if isinstance(value, list):
            return f"[{', '.join(map(show, value))}]"
        if isinstance(value, str) and quote == '"':
            return json.dumps(value, ensure_ascii=False)
        return repr(value)

    texts = [
        f"{call.name}({', '.join(f'{name}={show(value)}' for name, value in call.given.items())})"
        for call in calls
    ]
    return "; ".join(texts) or NO_CALL


def read(text: str) -> list[Call]:
    """The reverse of `write`. Python's own parser does the work, and nothing is executed."""
    if text.strip() == NO_CALL:
        return []
    try:
        statements = ast.parse(text.strip()).body
        calls = []
        for statement in statements:
            assert isinstance(statement, ast.Expr)
            assert isinstance(statement.value, ast.Call)
            assert isinstance(statement.value.func, ast.Name)
            assert not statement.value.args
            given = {k.arg: ast.literal_eval(k.value) for k in statement.value.keywords if k.arg}
            assert len(given) == len(statement.value.keywords)
            calls.append(Call(statement.value.func.id, given))
        assert calls
    except (SyntaxError, ValueError, AssertionError, MemoryError, RecursionError):
        raise ValueError(f"{text!r} is not a call like play(artist='Queen'), or no_call") from None
    return calls


def problem(
    calls: Sequence[Call], functions: Sequence[Function], request: str | None = None
) -> str | None:
    """Why these calls cannot be an answer to the request, in one sentence, or None.

    Without a request only the functions and the types of their arguments are checked.
    """
    known = {function.name: function for function in functions}
    for call in calls:
        if call.name not in known:
            return f"there is no function {call.name}"
        function = known[call.name]
        for name, value in call.given.items():
            param = function.param(name)
            if param is None:
                return f"{call.name} has no argument {name}"
            if value is ...:
                if not param.required:
                    return f"{call.name} does not need {name}, so leave it out"
            elif not param.type.accepts(value):
                return f"{call.name}: {name} should be {param.type}, not {value!r}"
            elif isinstance(param.type, Text) or param.type == ListOf(Text()):
                for text in value if isinstance(value, list) else [value]:
                    if request is not None and not stands_in(text, request):
                        only = "only a part of a word" if text in request else "not"
                        return f"{call.name}: {name} is {text!r}, which is {only} in the request"
        for param in function.params:
            if param.required and param.name not in call.given:
                return f"{call.name} needs {param.name}; write {param.name}=... if nobody said it"
    return None


def connect(calls: Iterable[Call], functions: Sequence[Function]) -> list[Call]:
    """Give every call its function, and put the arguments in the order of the signature."""
    known = {function.name: function for function in functions}
    connected = []
    for call in calls:
        order = [param.name for param in known[call.name].params]
        given = {name: call.given[name] for name in order if name in call.given}
        connected.append(Call(call.name, given, known[call.name]))
    return connected


def same(
    left: Sequence[Call],
    right: Sequence[Call],
    functions: Sequence[Function],
    today: date | None = None,
) -> bool:
    """Whether two answers do the same thing.

    Defaults are filled in and dates looked up in the calendar. The order of calls and list items
    does not matter, nor do capital letters in free text: no music player cares about "nina simone".
    """
    today = today or date.today()

    def effect(call: Call) -> str:
        function = next((f for f in functions if f.name == call.name), Function(call.name))
        values = {param.name: param.default for param in function.params if not param.required}
        values |= call.given
        for param in function.params:
            value = values.get(param.name)
            if isinstance(param.type, Date) and param.type.accepts(value):
                values[param.name] = dates.resolve(value, today).isoformat()
        return f"{call.name} {sorted((name, _loose(value)) for name, value in values.items())}"

    return sorted(map(effect, left)) == sorted(map(effect, right))


def _loose(value: Any) -> str:
    if isinstance(value, list):
        return f"[{', '.join(sorted(map(_loose, value)))}]"
    if isinstance(value, str):
        return repr(" ".join(value.casefold().split()))
    return repr(int(value) if isinstance(value, float) and value.is_integer() else value)
