"""Load a trained model and turn requests into calls."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Collection, Iterable, Sequence
from pathlib import Path
from typing import Any

from tinycall.calls import NO_CALL, Call, connect
from tinycall.data import clean
from tinycall.decode import Runner, choose, decode
from tinycall.grammar import Grammar
from tinycall.model import Prompt, load_base, load_lora, pick_device
from tinycall.schema import Function, SchemaError, from_json, from_python, load_functions

LONGEST_REQUEST = 1000  # characters; the model is trained on sentences, not on letters

Fallback = Callable[[str], "list[Call] | None"]


class Answer(list[Call]):
    """The calls that a request asks for. Empty if it asks for nothing the functions can do."""

    def __init__(
        self,
        calls: Iterable[Call],
        confidence: float,
        milliseconds: float,
        tokens: int = 0,
        sure: bool = True,
    ) -> None:
        super().__init__(calls)
        self.confidence = confidence  # probability of this answer among all valid answers
        self.milliseconds = milliseconds
        self.tokens = tokens  # what the model had to process, the request included
        self.sure = sure  # False if the confidence is below the limit and nobody else was asked

    def __str__(self) -> str:
        return "; ".join(map(str, self)) or NO_CALL


class Caller:
    """A trained model and the functions it knows. Call it with a request."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        functions: Sequence[Function],
        min_confidence: float = 0.0,
        fallback: Fallback | None = None,
    ) -> None:
        self.functions = list(functions)
        self.min_confidence = min_confidence
        self.fallback = fallback
        self.grammar = Grammar(self.functions, tokenizer)
        self.prompt = Prompt(tokenizer)
        self._run = Runner(model)
        self._lock = threading.Lock()  # the cache has room for one request at a time

    def __call__(
        self, request: str, only: Collection[str] | None = None, must_call: bool = False
    ) -> Answer:
        """The calls for a request, chosen among the functions in `only` if that is given."""
        started = time.perf_counter()
        request = clean(request)
        if not request:
            raise ValueError("the request is empty")
        if len(request) > LONGEST_REQUEST:
            raise ValueError(f"a request can have {LONGEST_REQUEST} characters, not {len(request)}")
        with self._lock:
            state = self.grammar.start(request, must_call, only)
            found = decode(self._run, choose(self.prompt(request), state))
        calls, sure = found.calls, found.confidence >= self.min_confidence
        if not sure and self.fallback and (other := self.fallback(request)) is not None:
            calls, sure = other, True
        milliseconds = (time.perf_counter() - started) * 1000
        calls = connect(calls, self.functions)
        return Answer(calls, found.confidence, milliseconds, found.tokens, sure)


def load(
    folder: str | Path,
    functions: Iterable[Callable[..., Any] | Function] | None = None,
    device: str | None = None,
    min_confidence: float = 0.0,
    fallback: Fallback | None = None,
) -> Caller:
    """Load what `tinycall train` has made.

    The Python functions are imported from the file they were trained from, if it still lies next to
    the folder. Pass `functions` if yours live somewhere else.
    """
    folder = Path(folder)
    try:
        info = json.loads((folder / "tinycall.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"{folder} is not a folder made by `tinycall train`") from error
    known = from_json(info["tools"])
    source = folder.parent / info["source"] if info.get("source") else None
    if functions is not None:
        known = same_functions(
            [f if isinstance(f, Function) else from_python(f) for f in functions], known
        )
    elif source and source.is_file():
        known = same_functions(load_functions(source), known)
    model, tokenizer = load_base(info["model"], pick_device(device), info.get("revision"))
    load_lora(model, folder)
    return Caller(model, tokenizer, known, min_confidence, fallback)


def same_functions(now: Sequence[Function], trained: Sequence[Function]) -> list[Function]:
    """The functions as they are now, after a check that the model was trained on the same ones."""
    current, before = ({f.name: f for f in functions} for functions in (now, trained))
    for name, function in before.items():
        if name not in current:
            raise SchemaError(f"{name} is gone since the training. Run `tinycall train` again")
        old = {p.name: (p.type, p.required, p.default) for p in function.params}
        new = {p.name: (p.type, p.required, p.default) for p in current[name].params}
        if list(old.items()) != list(new.items()):
            changed = [key for key in {**old, **new} if old.get(key) != new.get(key)] or list(new)
            raise SchemaError(
                f"{name}({', '.join(changed)}) has changed since the training. "
                "Run `tinycall data` and `tinycall train` again"
            )
    return [current[name] for name in before]
