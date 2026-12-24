"""New training sentences out of known ones, different ones in every epoch.

This costs nothing, and it teaches two things: names are copied, whatever they are, and one message
may ask for several things.
"""

from __future__ import annotations

import random
import unicodedata
from collections.abc import Sequence
from dataclasses import replace

from tinycall.calls import Call, write
from tinycall.data import Row
from tinycall.schema import Function, ListOf, Text
from tinycall.words import stands_in


def vary(rows: Sequence[Row], swapper: Swapper, swap: float, joined: float) -> list[Row]:
    """The rows of one epoch. `swap` and `joined` are the shares that are changed."""
    new = [swapper(row, swap) for row in rows]
    rng = swapper.rng
    pairs = [join(row, rng.choice(new), rng) if rng.random() < joined else None for row in new]
    return [pair or row for pair, row in zip(pairs, new, strict=True)]


class Swapper:
    """Puts other names into known sentences: "play Queen" becomes "play Nina Simone".

    A free text stands in the request word for word, so it can be exchanged in both places. This
    teaches the model to copy what it reads instead of remembering what it has seen.
    """

    def __init__(self, rows: Sequence[Row], functions: Sequence[Function], rng: random.Random):
        self.rng = rng
        self.kinds = {
            (function.name, param.name): param.name
            for function in functions
            for param in function.params
            if param.type in (Text(), ListOf(Text()))
        }
        self.pools: dict[tuple[str, bool], list[str]] = {}
        for row in rows:
            for _, name, text in self._texts(row.calls):
                pool = self.pools.setdefault((name, _is_latin(text)), [])
                if text not in pool:
                    pool.append(text)

    def _texts(self, calls: Sequence[Call]) -> list[tuple[int, str, str]]:
        found = []
        for number, call in enumerate(calls):
            for name, value in call.given.items():
                if (call.name, name) in self.kinds and value is not ...:
                    texts = value if isinstance(value, list) else [value]
                    found += [(number, name, text) for text in texts]
        return found

    def __call__(self, row: Row, share: float) -> Row:
        texts = self._texts(row.calls)
        if not texts or self.rng.random() >= share:
            return row
        request, new = row.request, {}
        for _, name, old in texts:
            other = self.rng.choice(self.pools[name, _is_latin(old)])
            swapped = request.replace(old, other)
            if request.count(old) == 1 and other not in request and stands_in(other, swapped):
                request, new[old] = swapped, other
        calls = []
        for call in row.calls:
            given = dict(call.given)
            for name, value in given.items():
                if (call.name, name) in self.kinds and value is not ...:
                    many = isinstance(value, list)
                    given[name] = [new.get(v, v) for v in value] if many else new.get(value, value)
            calls.append(Call(call.name, given, call.function))
        return replace(row, request=request, calls=calls)


def _is_latin(text: str) -> bool:
    return all(ord(char) < 0x250 for char in text if char.isalpha())


def join(first: Row, second: Row, rng: random.Random) -> Row | None:
    """One message with two requests in it, or None if they do not go together.

    A request that leaves something out stays alone, because the other one might fill the gap.
    """
    calls = [*first.calls, *second.calls]
    latin = _is_latin(first.request)
    if any(call.missing for call in calls) or latin != _is_latin(second.request):
        return None
    if len({write([call]) for call in calls}) < len(calls):
        return None
    if unicodedata.category(first.request[-1]).startswith("P"):
        glue = " " if latin else ""
    else:
        glue = rng.choice([". ", ", "] if latin else ["。", "，"])
    return replace(first, request=first.request + glue + second.request, calls=calls)
