"""Count what a model gets right, and sort what it gets wrong."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date

from tinycall.calls import Call, same, write
from tinycall.data import Row
from tinycall.schema import Choice, Date, Function, ListOf, Number, Text, Time, Type

Answers = Sequence["list[Call] | None"]  # None: the model wrote something that is not a call


@dataclass
class Rate:
    """A number of hits, with the interval that holds the true rate in 95 of 100 cases (Wilson)."""

    hits: float = 0
    total: int = 0

    def add(self, hit: bool) -> None:
        self.hits += hit
        self.total += 1

    @property
    def share(self) -> float:
        return self.hits / self.total if self.total else 0.0

    @property
    def interval(self) -> tuple[float, float]:
        if not self.total:
            return 0.0, 1.0
        z, n = 1.959964, self.total
        middle = (self.share + z * z / (2 * n)) / (1 + z * z / n)
        half = (
            z / (1 + z * z / n) * (self.share * (1 - self.share) / n + z * z / (4 * n * n)) ** 0.5
        )
        return max(0.0, middle - half), min(1.0, middle + half)

    def __str__(self) -> str:
        low, high = self.interval
        return f"{self.hits}/{self.total}  {self.share:.0%} ({low:.0%} to {high:.0%})"


@dataclass
class Report:
    exact: Rate = field(default_factory=Rate)  # the right functions with the right arguments
    names: Rate = field(default_factory=Rate)  # the right functions
    false_calls: Rate = field(default_factory=Rate)  # calls although no function fits
    functions: dict[str, Rate] = field(default_factory=lambda: defaultdict(Rate))
    arguments: dict[str, Rate] = field(default_factory=lambda: defaultdict(Rate))
    mistakes: Counter[str] = field(default_factory=Counter)
    failures: list[tuple[str, Row, list[Call] | None]] = field(default_factory=list)


def score(
    rows: Sequence[Row],
    answers: Answers,
    functions: Sequence[Function],
    today: date | None = None,
) -> Report:
    known = {function.name: function for function in functions}
    report = Report()
    for row, answer in zip(rows, answers, strict=True):
        accepted = [row.calls, *row.others]
        right = answer is not None and any(same(answer, a, functions, today) for a in accepted)
        given = sorted(call.name for call in answer or [])
        report.exact.add(right)
        report.names.add(answer is not None and any(given == _names(a) for a in accepted))
        if accepted == [[]]:
            report.false_calls.add(bool(answer))
        for name in {call.name for call in row.calls} or {"no_call"}:
            report.functions[name].add(right)
        for call, found in _pairs(row.calls, answer or []) if not row.others else ():
            for param in known[call.name].params:
                left, other = (Call(call.name, _only(c, param.name)) for c in (call, found))
                if param.name in call.given:
                    kind = "missing" if call.given[param.name] is ... else kind_name(param.type)
                    report.arguments[kind].add(same([left], [other], functions, today))
        if not right:
            mistake = explain(row, answer, functions, today)
            report.mistakes[mistake] += 1
            report.failures.append((mistake, row, answer))
    return report


def explain(
    row: Row, answer: list[Call] | None, functions: Sequence[Function], today: date | None = None
) -> str:
    """The kind of a mistake."""
    if answer is None:
        return "not a valid call"
    if not row.calls:
        return "called a function although none fits"
    if not answer:
        return "called nothing"
    if len(answer) != len(row.calls):
        return "wrong number of calls"
    if _names(answer) != _names(row.calls):
        return "wrong function"
    known = {function.name: function for function in functions}
    for call, found in _pairs(row.calls, answer):
        if set(found.missing) - set(call.missing):
            return "asked for something that was said"
        if set(call.missing) - set(found.missing):
            return "made up something that was not said"
        for param in known[call.name].params:
            left, other = (Call(call.name, _only(c, param.name)) for c in (call, found))
            if not same([left], [other], functions, today):
                if (param.name in call.given) != (param.name in found.given):
                    return "optional argument too many or too few"
                return f"wrong value: {kind_name(param.type)}"
    return "arguments mixed up between calls"


def kind_name(kind: Type) -> str:
    if isinstance(kind, ListOf):
        return "list"
    if isinstance(kind, Choice):
        return "true or false" if kind.values == (True, False) else "fixed value"
    return {Number: "number", Text: "text", Date: "date", Time: "time"}[type(kind)]


def _names(calls: Sequence[Call]) -> list[str]:
    return sorted(call.name for call in calls)


def _only(call: Call, name: str) -> dict:
    return {key: value for key, value in call.given.items() if key == name}


def _pairs(wanted: Sequence[Call], found: Sequence[Call]) -> list[tuple[Call, Call]]:
    """Calls of the same function, side by side."""
    rest = sorted(found, key=lambda call: write([call]))
    pairs = []
    for call in sorted(wanted, key=lambda call: write([call])):
        match = next((other for other in rest if other.name == call.name), None)
        if match:
            rest.remove(match)
            pairs.append((call, match))
    return pairs


def show(report: Report, examples: int = 5) -> str:
    """The report as text."""
    lines = [
        f"exactly right      {report.exact}",
        f"right function     {report.names}",
    ]
    if report.false_calls.total:
        lines.append(f"called in vain     {report.false_calls}")
    lines += ["", "by function"]
    width = max(map(len, report.functions), default=0)
    lines += [f"  {name:{width}}  {rate}" for name, rate in sorted(report.functions.items())]
    if report.arguments:
        lines += ["", "by kind of argument, where the function is right"]
        width = max(map(len, report.arguments))
        lines += [f"  {name:{width}}  {rate}" for name, rate in sorted(report.arguments.items())]
    if report.mistakes:
        lines += ["", "mistakes"]
    for mistake, count in report.mistakes.most_common():
        lines.append(f"  {count} x {mistake}")
        for _, row, answer in [f for f in report.failures if f[0] == mistake][:examples]:
            lines.append(f"      {row.request}")
            said = "?" if answer is None else write(answer)
            lines.append(f"        said {said}, right would be {write(row.calls)}")
    return "\n".join(lines)
