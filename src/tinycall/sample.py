"""Draw calls at random. Somebody else then writes the sentences that mean them."""

from __future__ import annotations

import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from tinycall import dates
from tinycall.calls import Call, write
from tinycall.schema import Choice, Date, Function, ListOf, Number, Param, Text, Time, Type

SHARES = {"call": 0.62, "several": 0.08, "missing": 0.1, "no_call": 0.2}
OPTIONAL = 0.35  # how often an optional argument is given
HELD_OUT = 0.2  # share of the free texts that only the test sentences use

NO_CALL = [
    "asks for something close to {name} that no function can do",
    "asks for something in the same field that no function can do",
    "asks a question about something that {name} deals with, without wanting it done",
    "says that what {name} does has already happened, or should not happen",
    "wants something from another field altogether",
    "is small talk, thanks, or a complaint",
]


@dataclass(frozen=True)
class Idea:
    """What a sentence has to say, before anybody has written it."""

    calls: list[Call]
    kind: str
    split: str = "train"
    hint: str = ""

    def __str__(self) -> str:
        return f"no_call: somebody who {self.hint}" if self.hint else write(self.calls, quote='"')


Pools = Mapping[str, Sequence[Any]]


def pool_key(param: Param) -> str:
    """Arguments with the same name, type and description share their values."""
    return f"{param.name}: {param.type}" + (f" ({param.description})" if param.description else "")


def needs_pool(kind: Type) -> bool:
    """Values that nobody can guess from the type alone."""
    if isinstance(kind, Number):
        return kind.low is None or kind.high is None
    return isinstance(kind, (Text, ListOf))


@dataclass
class Sampler:
    """Random calls. `pools` has realistic values for the arguments in `needs_pool`."""

    functions: Sequence[Function]
    pools: Pools
    rng: random.Random = field(default_factory=random.Random)

    def draw(self, split: str = "train") -> Idea:
        kind = self.rng.choices(list(SHARES), list(SHARES.values()))[0]
        if kind == "missing" and not any(p.required for f in self.functions for p in f.params):
            kind = "call"
        if kind == "no_call":
            hint = self.rng.choice(NO_CALL).format(name=self.function().name)
            return Idea([], kind, split, hint)
        if kind == "missing":
            return Idea([self.incomplete(split)], kind, split)
        if kind == "several":
            return Idea(self.several(split), kind, split)
        return Idea([self.call(self.function(), split)], kind, split)

    def function(self) -> Function:
        """Functions with more arguments have more to learn, so they come up more often."""
        return self.rng.choices(self.functions, [2 + len(f.params) for f in self.functions])[0]

    def call(self, function: Function, split: str) -> Call:
        given = {
            param.name: self.value(param, split)
            for param in function.params
            if param.required or self.rng.random() < OPTIONAL
        }
        return Call(function.name, given)

    def several(self, split: str) -> list[Call]:
        """Two different calls, now and then three. Half of the time of the same function."""
        first = self.function()
        alike = self.rng.random() < 0.5 and bool(first.params)
        count = 3 if self.rng.random() < 0.15 else 2
        calls = [self.call(first, split)]
        for _ in range(20):  # a function without arguments has nothing different to offer
            another = self.call(first if alike else self.function(), split)
            if len(calls) < count and write([another]) not in [write([call]) for call in calls]:
                calls.append(another)
        return calls

    def incomplete(self, split: str) -> Call:
        function = self.function()
        while not (required := [p.name for p in function.params if p.required]):
            function = self.function()
        gone = required if self.rng.random() < 0.3 else [self.rng.choice(required)]
        given = self.call(function, split).given
        return Call(function.name, {k: ... if k in gone else v for k, v in given.items()})

    def value(self, param: Param, split: str) -> Any:
        return self._draw(param.type, self.pools.get(pool_key(param), ()), split)

    def _draw(self, kind: Type, pool: Sequence[Any], split: str) -> Any:
        rng = self.rng
        if isinstance(kind, Choice):
            return rng.choice(kind.values)
        if isinstance(kind, Text):
            mine = _share(pool, split)
            return redraw_digits(rng.choice(mine), rng) if mine else "something"
        if isinstance(kind, Number):
            return rng.choice(pool) if pool else self._number(kind)
        if isinstance(kind, Time):
            minute = rng.choice(
                [0, 0, 0, 15, 30, 30, 45, rng.randrange(0, 60, 5), rng.randrange(60)]
            )
            return f"{rng.choice([*range(24), *range(6, 23)]):02}:{minute:02}"
        if isinstance(kind, Date):
            return self._date()
        if isinstance(kind.item, Choice):
            if pool and rng.random() < 0.6:
                return list(rng.choice(pool))
            chosen = rng.sample(kind.item.values, rng.randint(1, min(3, len(kind.item.values))))
            return [value for value in kind.item.values if value in chosen]
        count = rng.choice([1, 1, 2, 2, 3, 4])
        items: list[Any] = []
        for _ in range(count):
            item = self._draw(kind.item, pool, split)
            if item not in items:
                items.append(item)
        return items

    def _number(self, kind: Number) -> int | float:
        low = 1 if kind.low is None else kind.low
        high = low + 100 if kind.high is None else kind.high
        if not kind.whole:
            return round(self.rng.uniform(low, high), self.rng.choice([0, 1, 1, 2]))
        step = 10 if high - low >= 50 else 5 if high - low >= 25 else 1
        round_ones = [n for n in range(int(low), int(high) + 1) if n % step == 0]
        if round_ones and self.rng.random() < 0.6:
            return self.rng.choice(round_ones)
        return self.rng.randint(int(low), int(high))

    def _date(self) -> str:
        rng = self.rng
        way = rng.random()
        if way < 0.35:
            return f"+{rng.choice([0, 1, 1, 1, 2, 2, 3, 4, 5, 7, 10, 14])}"
        if way < 0.65:
            return rng.choice(dates.WEEKDAYS)
        day = date(2028, 1, 1) + timedelta(days=rng.randrange(366))
        return f"{day:%m-%d}" if way < 0.95 else f"{day.replace(day=min(day.day, 28), year=2027)}"


def _share(pool: Sequence[str], split: str) -> Sequence[str]:
    """The first texts of a pool are for the test sentences, all others for training."""
    held_out = max(1, round(len(pool) * HELD_OUT)) if len(pool) > 1 else 0
    return pool[:held_out] if split == "test" and held_out else pool[held_out:]


def redraw_digits(text: str, rng: random.Random) -> str:
    """A-10293 becomes A-48120: codes with random digits cannot be learned by heart."""
    if not re.fullmatch(r"#?[A-Za-z]{0,4}[-_ ]?\d{3,}", text):
        return text
    start = re.search(r"\d", text).start()  # type: ignore[union-attr]
    digits = str(rng.randint(1, 9)) + "".join(rng.choices("0123456789", k=len(text) - start - 1))
    return text[:start] + digits
