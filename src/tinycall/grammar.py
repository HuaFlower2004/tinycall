"""Every answer that a set of functions allows, as an automaton over tokens.

A state is a function without arguments. Call it, and it returns the tokens that may come next, each
with the state it leads to:

    state()  ->  {token: state, token: state, ...}

So the automaton is only built where the model really goes, and it may depend on the request: free
text can only be copied from there.

Every answer has exactly one spelling, and that spelling is what the model is trained on
(`Grammar.write`). This has two consequences. Where a state has a single token, nothing is left to
decide and the model does not have to run. And the probability of an answer is the product of the
decisions on the way to it.

Constrained decoding often costs accuracy because the text that is filled in gets other tokens than
the same text had in training. Here both come from the same place.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass
from decimal import Decimal
from functools import cached_property
from typing import Any

from tinycall import calls, dates
from tinycall.calls import Call
from tinycall.schema import Choice, Date, Function, ListOf, Number, Param, Text, Time, Type

State = Callable[[], dict[int, "State"]]

DIGITS = 15  # as many as a float can hold
DECIMALS = 6
LONGEST_LIST = 12  # numbers
LONGEST_COPY = 40  # words


@dataclass(frozen=True)
class Done:
    """The end of an answer. It knows which calls the way here has spelled."""

    calls: list[Call]

    def __call__(self) -> dict[int, State]:
        return {}


def spell(tokens: Sequence[int], then: State) -> State:
    """Exactly these tokens, and after them `then`."""
    return (lambda: {tokens[0]: spell(tokens[1:], then)}) if tokens else then


def either(*states: State) -> State:
    """Any of the states. Where some begin with the same token, the decision between them waits."""

    def edges() -> dict[int, State]:
        following: dict[int, list[State]] = {}
        for state in states:
            for token, then in state().items():
                following.setdefault(token, []).append(then)
        # Two ways to the end with the same tokens mean the same, like a word that occurs twice.
        return {
            token: then[0] if len(then) == 1 or isinstance(then[0], Done) else either(*then)
            for token, then in following.items()
        }

    return edges


def follow(state: State, tokens: Sequence[int]) -> list[Call] | None:
    """The calls that these tokens spell, or None if the automaton does not allow them."""
    for token in tokens:
        edges = state()
        if token not in edges:
            return None
        state = edges[token]
    return state.calls if isinstance(state, Done) else None


@dataclass(frozen=True)
class Syntax:
    """How calls are written down, and how to read them back if a model wrote without a grammar."""

    before: str
    open: str
    key: str
    assign: str
    close: str
    between: str
    true: str
    false: str
    missing: str
    spoken_dates: bool  # +1 and friday, or only 2027-03-31
    read: Callable[[str], list[Call]]

    def plain(self, value: str | int | bool) -> str:
        """A value without quotes around it."""
        if isinstance(value, bool):
            return self.true if value else self.false
        return json.dumps(value, ensure_ascii=False)[1:-1] if isinstance(value, str) else str(value)


def _read_python(text: str) -> list[Call]:
    return calls.read("; ".join(text.strip().splitlines())) if text.strip() else []


def _read_hermes(text: str) -> list[Call]:
    found = []
    for body in re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", text, re.DOTALL):
        data = json.loads(body)
        name = data.get("name") if isinstance(data, dict) else None
        given = (data.get("arguments") or {}) if name else None
        if not isinstance(name, str) or not isinstance(given, dict):
            raise ValueError(f"{body!r} is not a call")
        found.append(Call(name, {k: ... if v is None else v for k, v in given.items()}))
    return found


# What a trained model writes: set_light(room="hall", on=False)
PYTHON = Syntax("", "(", "{}", "=", ")", "\n", "True", "False", "...", True, _read_python)

# What Qwen and many others write without training. It takes about twice as many tokens.
HERMES = Syntax(
    before='<tool_call>\n{"name": "',
    open='", "arguments": {',
    key='"{}":',
    assign=" ",
    close="}}\n</tool_call>",
    between="\n",
    true="true",
    false="false",
    missing="null",
    spoken_dates=False,
    read=_read_hermes,
)


class Grammar:
    """The answers for a set of functions, spelled with the tokens of one model."""

    def __init__(
        self,
        functions: Sequence[Function],
        tokenizer: Any,
        syntax: Syntax = PYTHON,
        max_calls: int = 8,
    ) -> None:
        self.functions = list(functions)
        self.syntax = syntax
        self.max_calls = max_calls
        self.end: int = tokenizer.eos_token_id
        self._tokenizer = tokenizer
        self._cache: dict[str, tuple[int, ...]] = {}
        self._trees: dict[str, _Tree] = {}
        kinds = {param.type for function in self.functions for param in function.params}
        listed = _TIMES * (Time() in kinds) + _DATES * (Date() in kinds)
        if listed:  # one by one would take a quarter of a second
            ids = tokenizer(listed, add_special_tokens=False)["input_ids"]
            self._cache.update(zip(listed, map(tuple, ids), strict=True))

    def start(
        self, request: str, must_call: bool = False, only: Collection[str] | None = None
    ) -> State:
        """The end right away, which means no call, or up to `max_calls` calls."""
        functions = [f for f in self.functions if only is None or f.name in only]
        call = self._call(_Source(request, functions, self), [])
        return call if must_call else either(lambda: {self.end: Done([])}, call)

    def write(self, answer: Sequence[Call]) -> list[int]:
        """The tokens of an answer, up to and including the end. This is what training aims at."""
        syntax = self.syntax
        written: list[int] = []
        for number, call in enumerate(answer):
            function = next(f for f in self.functions if f.name == call.name)
            written += self.tokens((syntax.between if number else "") + syntax.before)
            written += self.tokens(call.name)
            lead, closing = syntax.open, ""
            for param in function.params:
                if param.name not in call.given:
                    continue
                key = closing + lead + syntax.key.format(param.name)
                value = call.given[param.name]
                if value is ...:
                    written += self.tokens(key + syntax.assign + syntax.missing)
                    closing = ""
                else:
                    opening, sign = self._join(param.type)
                    written += self.tokens(key + opening)
                    written += self._write_value(param.type, value, sign)
                    closing = _quotes(param.type)[1]
                lead = ", "
            written += self.tokens(closing + ("" if call.given else lead) + syntax.close)
        return [*written, self.end]

    def tokens(self, text: str) -> tuple[int, ...]:
        """The tokens of a fixed piece of an answer."""
        if text not in self._cache:
            ids = self._tokenizer(text, add_special_tokens=False)["input_ids"]
            self._cache[text] = tuple(ids)
        return self._cache[text]

    def copied(self, texts: list[str]) -> list[tuple[int, ...]]:
        """The tokens of pieces of a request. An <|im_end|> in a request is just some characters."""
        if not texts:
            return []
        texts = [self.syntax.plain(text) for text in texts]
        encoded = self._tokenizer(texts, add_special_tokens=False, split_special_tokens=True)
        return [tuple(ids) for ids in encoded["input_ids"]]

    # Calls and their arguments

    def _call(self, source: _Source, done: list[Call]) -> State:
        lead = self.tokens((self.syntax.between if done else "") + self.syntax.before)
        starts = [
            spell(lead + self.tokens(f.name), self._arguments(source, done, f, 0, {}, ""))
            for f in source.functions
        ]
        return either(*starts)

    def _arguments(
        self,
        source: _Source,
        done: list[Call],
        function: Function,
        index: int,
        given: dict[str, Any],
        closing: str,
    ) -> State:
        """The rest of a call: arguments from `index` on, in the order of the signature.

        `closing` is the quote or bracket that the previous value still needs. It is spelled
        together with what follows, because tokenizers like to join the two.
        """

        def edges() -> dict[int, State]:
            options = []
            lead = closing + (", " if given else self.syntax.open)
            for i in range(index, len(function.params)):
                param = function.params[i]
                key = lead + self.syntax.key.format(param.name)

                def then(value: Any, i: int = i, param: Param = param) -> State:
                    quote = "" if value is ... else _quotes(param.type)[1]
                    more = {**given, param.name: value}
                    return self._arguments(source, done, function, i + 1, more, quote)

                opening, sign = self._join(param.type)
                if values := self._value(source, param.type, sign, then):
                    options.append(spell(self.tokens(key + opening), values))
                if param.required:
                    missing = self.tokens(key + self.syntax.assign + self.syntax.missing)
                    options.append(spell(missing, then(...)))
                    break
            else:
                last = closing + ("" if given else self.syntax.open) + self.syntax.close
                call = Call(function.name, given)
                options.append(spell(self.tokens(last), self._after_call(source, [*done, call])))
            return either(*options)()

        return edges

    def _after_call(self, source: _Source, done: list[Call]) -> State:
        def end() -> dict[int, State]:
            return {self.end: Done(done)}

        return either(end, self._call(source, done)) if len(done) < self.max_calls else end

    def _join(self, kind: Type) -> tuple[str, str]:
        """What joins a name to its value, cut in two where tokenizers cut it.

        The first part is spelled with the name, as in `room="`. The second is spelled with the
        value, because `=True` and ` true` are single tokens for many models.
        """
        opening, sign = _quotes(kind)[0], self.syntax.assign
        return ("", sign) if isinstance(kind, Choice) and not opening else (sign + opening, "")

    # Values. `then` says what follows once the value is known.

    def _value(
        self, source: _Source, kind: Type, sign: str, then: Callable[[Any], State]
    ) -> State | None:
        """All values of a type, or None if there are none, like text from an empty request."""
        if isinstance(kind, ListOf):
            return self._items(source, kind.item, then, [], 0)
        if isinstance(kind, Number):
            return self._number(kind, "", then)
        if isinstance(kind, Text):
            options = [spell(ids, then(text)) for text, ids, _ in self._options(source, kind, 0)]
            return either(*options) if options else None
        listed = self._tree(kind, sign).state(then)
        if isinstance(kind, Date):
            return either(listed, *(self._full_date(year, then) for year in dates.YEARS))
        return listed

    def _tree(self, kind: Choice | Date | Time, sign: str) -> _Tree:
        key = f"{kind!r} {sign}"  # as keys, the types would be equal: True == 1
        if key not in self._trees:
            values = _TIMES if isinstance(kind, Time) else _DATES * self.syntax.spoken_dates
            if isinstance(kind, Choice):
                values = kind.values
            self._trees[key] = _Tree()
            for value in values:
                self._trees[key].add(value, self.tokens(sign + self.syntax.plain(value)))
        return self._trees[key]

    def _options(
        self, source: _Source, kind: Type, position: int
    ) -> Iterator[tuple[Any, tuple[int, ...], int]]:
        """The items a list can go on with, their tokens, and the position after each of them."""
        if isinstance(kind, Text):
            for start, end, ids in source.pieces:
                if start >= position:
                    yield source.text[start:end], ids, end
        elif isinstance(kind, Choice):
            for number in range(position, len(kind.values)):
                value = kind.values[number]
                yield value, self.tokens(self.syntax.plain(value)), number + 1

    def _items(
        self,
        source: _Source,
        kind: Type,
        then: Callable[[Any], State],
        before: list[Any],
        position: int,
    ) -> State | None:
        """The items of a list from `position` on.

        Text comes in the order of the request and fixed values in the order of their declaration,
        nothing twice. So a list has one spelling, and it cannot go on forever.
        """
        opening, closing = _quotes(kind)

        def after(value: Any, position: int) -> State:
            def edges() -> dict[int, State]:
                items = [*before, value]
                ways = [then(items)]
                if more := self._items(source, kind, then, items, position):
                    ways.append(spell(self.tokens(closing + ", " + opening), more))
                return either(*ways)()

            return edges

        if isinstance(kind, Number):
            if len(before) == LONGEST_LIST:
                return None
            return self._number(kind, "", lambda value: after(value, 0))
        options = [spell(ids, after(v, p)) for v, ids, p in self._options(source, kind, position)]
        return either(*options) if options else None

    def _number(self, kind: Number, written: str, then: Callable[[Any], State]) -> State:
        """A number, character by character, that ends up between its bounds."""

        def edges() -> dict[int, State]:
            options = [
                spell(self.tokens(char), self._number(kind, written + char, then))
                for char in "-.0123456789"
                if can_become_number(written + char, kind)
            ]
            if is_number(written, kind):
                options.append(then(float(written) if "." in written else int(written)))
            return either(*options)()

        return edges

    def _full_date(self, year: int, then: Callable[[Any], State]) -> State:
        def edges() -> dict[int, State]:
            days = [f"-{day}" for day in dates.days_of_the_year(year)]
            return either(*(spell(self.tokens(day), then(f"{year}{day}")) for day in days))()

        return spell(self.tokens(str(year)), edges)

    def _write_value(self, kind: Type, value: Any, sign: str = "") -> tuple[int, ...]:
        if isinstance(kind, ListOf):
            opening, closing = _quotes(kind.item)
            written: tuple[int, ...] = ()
            for item in value:
                written += self.tokens(closing + ", " + opening) if written else ()
                written += self._write_value(kind.item, item)
            return written
        if isinstance(kind, Number):
            return tuple(token for char in number_text(value) for token in self.tokens(char))
        if isinstance(kind, Date) and len(value) == len("2027-03-31"):
            return self.tokens(value[:4]) + self.tokens(value[4:])
        if isinstance(kind, Text):
            return self.copied([value])[0]
        return self.tokens(sign + self.syntax.plain(value))


class _Tree:
    """Values that can be listed, sorted by their tokens.

    A day has 1,440 minutes. The tree is built once, and then a state only has to look at the few
    tokens that can come next.
    """

    def __init__(self) -> None:
        self.values: list[Any] = []  # the one that ends here, if any
        self.longer: dict[int, _Tree] = {}

    def add(self, value: Any, tokens: Sequence[int]) -> None:
        tree = self
        for token in tokens:
            tree = tree.longer.setdefault(token, _Tree())
        tree.values.append(value)

    def state(self, then: Callable[[Any], State]) -> State:
        def edges() -> dict[int, State]:
            return {token: tree.state(then) for token, tree in self.longer.items()}

        return either(*map(then, self.values), edges) if self.values else edges


_TIMES = [f"{hour:02}:{minute:02}" for hour in range(24) for minute in range(60)]
_DATES = [
    *(f"+{days}" for days in range(dates.FARTHEST + 1)),
    *dates.WEEKDAYS,
    *dates.days_of_the_year(2028),  # a leap year
]


def _quotes(kind: Type) -> tuple[str, str]:
    """What stands before and after a value."""
    if isinstance(kind, ListOf):
        opening, closing = _quotes(kind.item)
        return "[" + opening, closing + "]"
    bare = isinstance(kind, Number) or (
        isinstance(kind, Choice) and type(kind.values[0]) is not str
    )
    return ("", "") if bare else ('"', '"')


# Text is copied from the request, whole words at a time.


class _Source:
    """A request, the functions that may answer it, and the pieces that can be copied from it."""

    def __init__(self, text: str, functions: list[Function], grammar: Grammar) -> None:
        self.text = text
        self.functions = functions
        self._grammar = grammar

    @cached_property
    def pieces(self) -> list[tuple[int, int, tuple[int, ...]]]:
        """Every run of words: where it starts, where it ends, and its tokens."""
        words = find_words(self.text)
        spans = [
            (words[first][0], words[last][1])
            for first in range(len(words))
            for last in range(first, min(first + LONGEST_COPY, len(words)))
        ]
        tokens = self._grammar.copied([self.text[start:end] for start, end in spans])
        return [(start, end, ids) for (start, end), ids in zip(spans, tokens, strict=True)]


def find_words(text: str) -> list[tuple[int, int]]:
    """Where the words of a text start and end.

    Letters and digits stick together. Every other sign is a word of its own, and so is every
    character of a script that puts no spaces between words.
    """
    words: list[tuple[int, int]] = []
    in_word = False
    for position, char in enumerate(text):
        category = unicodedata.category(char)[0]
        letter = category in "LN" and not _written_without_spaces(char)
        accent = category == "M" and bool(words) and words[-1][1] == position
        if accent or (letter and in_word):
            words[-1] = (words[-1][0], position + 1)
        elif char.isspace():
            in_word = False
        else:
            words.append((position, position + 1))
            in_word = letter
    return words


def _written_without_spaces(char: str) -> bool:
    code = ord(char)
    return (
        0x0E00 <= code <= 0x0EFF  # Thai, Lao
        or 0x1000 <= code <= 0x109F  # Burmese
        or 0x1780 <= code <= 0x17FF  # Khmer
        or 0x3040 <= code <= 0x30FF  # Japanese
        or 0x3400 <= code <= 0x9FFF  # Chinese
        or 0xF900 <= code <= 0xFAFF
        or 0x20000 <= code <= 0x323AF
    )


# Numbers have to stop at the right digit. Before every digit the question is whether the text can
# still become a number between the bounds. Everything is counted in units of the last decimal.


def number_text(value: float) -> str:
    """The one spelling of a number: 21, 21.5, -0.25. Never 21.0 or 2e1."""
    text = f"{value:.{DECIMALS}f}" if isinstance(value, float) else str(value)
    return text.rstrip("0").rstrip(".") if "." in text else text


def is_number(text: str, kind: Number) -> bool:
    spelling = r"-?(0|[1-9]\d*)" if kind.whole else r"-?(0|[1-9]\d*)(\.\d*[1-9])?"
    if text == "-0" or not re.fullmatch(spelling, text):
        return False
    low, high = _limits(kind)
    units = Decimal(text).scaleb(_places(kind))
    return units == int(units) and low <= units <= high


def can_become_number(text: str, kind: Number) -> bool:
    """Whether a number between the bounds starts with this text (or is this text)."""
    match = re.fullmatch(r"(-?)(?:(0|[1-9]\d*)(?:\.(\d*))?)?", text)
    if not match:
        return False
    minus, whole, decimals = match.groups()
    places, (low, high) = _places(kind), _limits(kind)
    if whole is None:
        return low < 0 or not minus
    # The numbers that start with this text fill one or more ranges.
    ranges = []
    if decimals is None:
        unit = 10**places
        longer = range(DIGITS - places - len(whole) + 1) if whole != "0" else range(1)
        for zeros in longer:
            first = int(whole) * 10**zeros * unit
            ranges.append((first, first + 10**zeros * unit - 1))
    elif len(decimals) <= places and not kind.whole:
        unit = 10 ** (places - len(decimals))
        first = int(whole + decimals) * unit
        # 2.50 has to go on, or it would be a second spelling of 2.5
        ranges.append((first + 1 if decimals[-1:] in ("", "0") else first, first + unit - 1))
    if minus:
        ranges = [(-last, min(-first, -1)) for first, last in ranges]
    return any(max(first, low) <= min(last, high) for first, last in ranges)


def _places(kind: Number) -> int:
    return 0 if kind.whole else DECIMALS


def _limits(kind: Number) -> tuple[int, int]:
    most = 10**DIGITS - 1
    low, high = (
        None if bound is None else Decimal(str(bound)).scaleb(_places(kind))
        for bound in (kind.low, kind.high)
    )
    return (
        -most if low is None else max(-most, math.ceil(low)),
        most if high is None else min(most, math.floor(high)),
    )
