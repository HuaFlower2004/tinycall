import enum
import json
from datetime import date, time
from typing import Annotated, Literal

import pytest
from conftest import EXAMPLES, ROOT

from tinycall.schema import (
    Choice,
    Date,
    ListOf,
    Number,
    SchemaError,
    Text,
    Time,
    from_json,
    from_python,
    load_functions,
)


class Color(enum.Enum):
    RED = "red"
    DARK_BLUE = "dark blue"


class Limits:
    """Looks like annotated_types.Interval."""

    ge, gt, le, lt = None, 0, 10, None


class FieldInfo:
    """Looks like the result of pydantic.Field(ge=1, description=...)."""

    description = "how many"
    metadata = [type("Ge", (), {"ge": 1})()]  # noqa: RUF012


@pytest.mark.parametrize(
    ("hint", "expected", "required"),
    [
        (str, Text(), True),
        (bool, Choice((True, False)), True),
        (int, Number(True), True),
        (float, Number(False), True),
        (date, Date(), True),
        (time, Time(), True),
        (Color, Choice(("red", "dark blue")), True),
        (Literal["a", "b"], Choice(("a", "b")), True),
        (Literal[1, 10], Choice((1, 10)), True),
        (int | None, Number(True), False),
        (list[Literal["a", "b"]], ListOf(Choice(("a", "b"))), True),
        (list[str] | None, ListOf(Text()), False),
        (Annotated[int, range(0, 101)], Number(True, 0, 100), True),
        (Annotated[int, range(5, 9)] | None, Number(True, 5, 8), False),
        (Annotated[int, Limits], Number(True, 1, 10), True),
        (Annotated[int, FieldInfo], Number(True, 1), True),
        (Annotated[float | None, FieldInfo], Number(False, 1), False),
    ],
)
def test_types(hint, expected, required):
    def f(x):
        pass

    f.__annotations__["x"] = hint
    param = from_python(f).params[0]
    assert (param.type, param.required) == (expected, required)


def test_docstrings_and_defaults():
    def play(
        artist: Annotated[str, "who"], volume: int = 50, how: Color = Color.RED, at: time = time(7)
    ):
        """Play music
        of an artist.

        Args:
            volume (int): from 0 to 100
            how: the mood
        """

    function = from_python(play)
    assert function.description == "Play music of an artist."
    assert [p.description for p in function.params] == ["who", "from 0 to 100", "the mood", ""]
    assert [p.default for p in function.params] == [None, 50, "red", "07:00"]
    assert [p.required for p in function.params] == [True, False, False, False]


def bare(x):
    pass


def rest(*names: str):
    pass


def mapping(x: dict):
    pass


def either(x: int | str):
    pass


def mixed(x: Literal["a", 1]):
    pass


def nested(x: list[list[int]]):
    pass


def bad_default(x: Annotated[int, range(0, 10)] = 10):
    pass


def unknown(x: "Nowhere"):  # noqa: F821
    pass


@pytest.mark.parametrize(
    ("function", "message"),
    [
        (bare, r"bare\(x\) has no type. Write for example x: str"),
        (rest, r"rest\(names\): only ordinary named arguments"),
        (mapping, r"mapping\(x\): dict is not supported. Use str, int"),
        (either, r"either\(x\): int \| str is not supported"),
        (mixed, r"mixed\(x\): the fixed values have to be all strings or all whole numbers"),
        (nested, r"nested\(x\): list\[list\[int\]\] is not supported"),
        (bad_default, r"bad_default\(x\): the default 10 is not a whole number from 0 to 9"),
        (unknown, r"unknown: cannot read the types: name 'Nowhere' is not defined"),
    ],
)
def test_what_cannot_be_learned_is_refused_in_one_sentence(function, message):
    with pytest.raises(SchemaError, match=message) as error:
        from_python(function)
    assert "\n" not in str(error.value)


@pytest.mark.parametrize("name", EXAMPLES)
def test_examples_survive_the_trip_through_json(name):
    functions = load_functions(ROOT / "examples" / f"{name}.py")
    assert len(functions) == {"home": 8, "git": 12, "support": 15}[name]
    text = json.dumps([function.to_json() for function in functions])
    assert from_json(json.loads(text)) == functions


def test_load_takes_public_functions_of_the_file_only(tmp_path):
    folder = tmp_path / "with space 目录"
    folder.mkdir()
    (folder / "helper.py").write_text("def shout(x: str): return x.upper()", encoding="utf-8")
    (folder / "git.py").write_text(
        "from os.path import join\nfrom helper import shout\n"
        "def say(x: str):\n    return shout(x)\ndef _hidden(x): ...\nclass C: ...\n",
        encoding="utf-8",
    )
    functions = load_functions(folder / "git.py")
    assert [f.name for f in functions] == ["say"]
    assert functions[0].run("hi") == "HI"


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("missing.py", None, "there is no file"),
        ("empty.py", "", "empty.py has no public functions"),
        ("broken.py", "def f(:", "cannot import broken.py: SyntaxError"),
        ("notes.txt", "", "neither a .py nor a .json file"),
        ("broken.json", "{", "broken.json is not valid JSON"),
        ("empty.json", "[]", "should be a list of tool definitions"),
        ("nameless.json", "[{}]", "a tool needs a function with a name"),
        (
            "deep.json",
            '[{"name": "f", "parameters": {"properties": {"x": {"type": "object"}}}}]',
            r"f\(x\): this JSON type is not supported",
        ),
    ],
)
def test_bad_files(tmp_path, name, content, message):
    path = tmp_path / name
    if content is not None:
        path.write_text(content, encoding="utf-8")
    with pytest.raises(SchemaError, match=message):
        load_functions(path)
