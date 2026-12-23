"""Training data: requests with the calls that they ask for.

The call comes first. It is drawn at random, and a teacher writes a sentence that means it, in a
style that is drawn at random too. Then the teacher gets the bare sentence and has to say which call
it asks for. The sentence is only kept if both calls are the same.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from tinycall.calls import Call, connect, problem, read, same, write
from tinycall.sample import Idea, Pools, Sampler, needs_pool, pool_key
from tinycall.schema import Choice, Date, Function, ListOf, Number, Text, Time
from tinycall.teachers import Desk

BATCH = 20  # sentences per question to the teacher
TWINS = 0.6  # share of common letter triples that makes two sentences the same wording

STYLES = [
    "as few words as possible",
    "a polite question",
    "a hint: says what is wrong or what they want to happen, not what to do",
    "everyday slang or a figure of speech",
    "first the reason, then the wish",
    "typed in a hurry: small letters, no punctuation, one typo",
    "spoken: all numbers and times as words, maybe with an um",
    "annoyed or impatient",
    "a complete, formal sentence",
    "corrects themselves halfway through",
    "mentions a detail that does not matter",
    "the most important word comes first",
    "says it in a roundabout way",
    "plain and direct, like most people",
    "plain and direct, like most people",
    "just states a fact, and the wish follows from it",
]


@dataclass
class Row:
    """One line of a data file."""

    request: str
    calls: list[Call]
    split: str = "train"
    note: str = ""
    others: list[list[Call]] = field(default_factory=list)  # answers that are right as well


def save(rows: Iterable[Row], path: Path) -> None:
    lines = []
    for row in rows:
        line: dict[str, Any] = {"request": row.request, "calls": write(row.calls)}
        if row.others:
            line["or"] = [write(calls) for calls in row.others]
        line["split"] = row.split
        if row.note:
            line["note"] = row.note
        lines.append(json.dumps(line, ensure_ascii=False) + "\n")
    path.write_text("".join(lines), encoding="utf-8", newline="\n")


def load(path: Path, functions: Sequence[Function]) -> list[Row]:
    """Read a data file. People edit these by hand, so every complaint names the line."""
    if not path.is_file():
        raise ValueError(f"there is no file {path}")
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        where = f"{path.name}:{number}"
        try:
            data = json.loads(line)
            request = clean(data["request"])
            calls = read(data["calls"])
            others = [read(text) for text in data.get("or", [])]
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError(f'{where}: a line needs "request" and "calls"') from error
        except ValueError as error:
            raise ValueError(f"{where}: {error}") from error
        if not request:
            raise ValueError(f"{where}: the request is empty")
        if complaint := problem(calls, functions, request):
            raise ValueError(f"{where}: {complaint}")
        calls = connect(calls, functions)
        note = str(data.get("note", ""))
        rows.append(Row(request, calls, data.get("split", "train"), note, others))
    return rows


def clean(request: str) -> str:
    """No space around it, and no half characters, which would crash the tokenizer."""
    return request.encode("utf-8", "replace").decode("utf-8").strip()


# What the teacher is told


def describe(functions: Sequence[Function]) -> str:
    """The functions in plain words."""
    lines = []
    for function in functions:
        names = [p.name if p.required else f"{p.name}={p.default!r}" for p in function.params]
        lines.append(f"{function.name}({', '.join(names)})  {function.description}")
        for param in function.params:
            note = f" ({param.description})" if param.description else ""
            need = "" if param.required else "optional, "
            lines.append(f"    {param.name}: {need}{param.type}{note}")
    return "\n".join(lines)


def _kinds(functions: Sequence[Function]) -> set[type]:
    types = [param.type for function in functions for param in function.params]
    return {type(kind) for kind in types} | {type(k.item) for k in types if isinstance(k, ListOf)}


def _notes(functions: Sequence[Function]) -> str:
    """Rules that only matter if there are arguments of that kind."""
    kinds, notes = _kinds(functions), []
    if Text in kinds:
        free = [
            f"{function.name}({param.name})"
            for function in functions
            for param in function.params
            if param.type in (Text(), ListOf(Text()))
        ]
        notes.append(
            f"- Free text is copied from the message, character by character. This is the case for "
            f"{', '.join(free)}. All other values are ideas that people express in their own words."
        )
    if Date in kinds:
        notes.append(
            '- Dates: "+0" is today, "+1" tomorrow, "+14" in two weeks. "friday" is the next '
            'Friday, "03-31" the next 31 March, and "2027-03-31" is only for messages with a year.'
        )
    if Time in kinds:
        notes.append('- Times have 24 hours: "06:45" is a quarter to seven in the morning.')
    return "\n".join(notes)


WRITER = (
    "You write messages that people send to an app. Real people are brief, sloppy and all "
    "different, so no two messages sound alike. They have never seen how the app works inside."
)

WRITE = """The app has these functions:

{functions}

Write one message for every line below. A line has a number, the language, the style of the \
person, and what this person wants.

- hang_up(line="blue", now=True) means that the person wants exactly this call. The message must \
make every value clear, and must not ask for anything else.
- Three dots, as in hang_up(line=..., now=True), stand for something the person forgot to say. The \
message must neither say it nor hint at it.
- Leave out what the call leaves out: if an optional argument is not in the line, the message says \
nothing about it.
- After no_call you read what kind of message it is. None of the functions can help with it.
- People do not know the names of functions, arguments and values. Nobody says "living_room".
- If nobody would ever want what a line says, write only a minus sign for it.
{notes}

{lines}

Answer with one line per message: the number, a vertical bar, the message. Nothing else."""

READER = "You work out which functions of an app a message asks for. You also understand hints."

READ = """The app has these functions:

{functions}

Say for every message below which calls it asks for.

- Write calls like this: hang_up(line="blue", now=True). If a message asks for several, separate \
them with a semicolon, in the order of the message.
- A hint is a request too. Who says what is wrong, what has run out or what they are about to do \
wants the app to act, if one of its functions is made for that.
- If a required argument is not in the message, write three dots: hang_up(line=..., now=True).
- Leave out optional arguments that the message does not mention.
- Write no_call if none of the functions can do what the message is about. This is also right for \
a question that only wants an answer, for small talk, and if something has already been done or \
should not be done.
{notes}

{lines}

Answer with one line per message: the number, a vertical bar, the calls. Nothing else."""

INVENTOR = "You fill a database with realistic values. You write bare values, never sentences."

INVENT = """These functions of an app have an argument called {name}:

{functions}

Write {count} realistic values of {name} itself, all different, common and unusual ones. Not the \
messages in which people ask for something, only the value that ends up in {name}. {rules}

Answer with one JSON list, like {example}, and nothing else."""


def numbered(answer: str, count: int) -> list[str | None]:
    """The lines ``3 | text`` of an answer, in order. None where the teacher left one out."""
    found = dict(re.findall(r"^\s*(\d+)\s*[|.:)]\s*(\S.*?)\s*$", answer, re.MULTILINE))
    return [found.get(str(number + 1)) for number in range(count)]


# From a random call to a checked row


def make_pools(functions: Sequence[Function], desk: Desk, language: str) -> Pools:
    """Ask for realistic values where a type alone does not say what people would write."""
    params = {pool_key(p): p for f in functions for p in f.params if needs_pool(p.type)}
    questions = []
    for key, param in params.items():
        users = [f for f in functions if any(pool_key(p) == key for p in f.params)]
        count, example, rules = 20, "[5, 12, 40]", "Prefer the values that people need most often."
        if param.type in (Text(), ListOf(Text())):
            count, example = 60, '["one value", "another value"]'
            rules = (
                f"The people speak {language}, so write what they would write. Keep every value as "
                "short as people say it. E-mail addresses end in example.com or example.org."
            )
        elif isinstance(param.type, ListOf):
            example = json.dumps([_example(param.type.item, 1), _example(param.type.item, 3)])
        prompt = INVENT.format(
            name=param.name, functions=describe(users), count=count, rules=rules, example=example
        )
        questions.append((INVENTOR, prompt))
    pools = {}
    for (key, param), answer in zip(params.items(), desk.ask_all(questions), strict=True):
        match = re.search(r"\[.*\]", answer, re.DOTALL)
        try:
            values = json.loads(match[0]) if match else []
        except ValueError:
            values = []
        kind = param.type
        if kind == ListOf(Text()):  # the pool has single items, but some teachers answer with lists
            kind = Text()
            values = [
                v for value in values for v in (value if isinstance(value, list) else [value])
            ]
        good = [v.strip() if isinstance(v, str) else v for v in values]
        good = [v for n, v in enumerate(good) if kind.accepts(v) and v not in good[:n]]
        if not good:
            raise ValueError(f"the teacher had no usable values for {param.name}")
        pools[key] = good
    return pools


def _example(kind: Choice | Number | Text, count: int) -> list[Any]:
    return list(kind.values[:count]) if isinstance(kind, Choice) else list(range(1, count + 1))


def write_rows(
    functions: Sequence[Function],
    desk: Desk,
    count: int,
    languages: Sequence[str] = ("English",),
    seed: int = 0,
    held_out: float = 0.15,
) -> list[Row]:
    """`count` checked rows, two thirds of them in the first language."""
    samplers = {
        name: Sampler(functions, make_pools(functions, desk, name), random.Random(f"{seed} {name}"))
        for name in languages
    }
    weights = [2, *([1 / (len(languages) - 1)] * (len(languages) - 1))] if languages[1:] else [1]
    rng = random.Random(seed)
    kept: list[Row] = []
    while len(kept) < count:
        ideas, notes = [], []
        for _ in range(BATCH * max(1, round((count - len(kept)) * 1.2 / BATCH))):
            language = rng.choices(languages, weights)[0]
            split = "test" if rng.random() < held_out else "train"
            ideas.append(samplers[language].draw(split))
            notes.append(f"{language}; {rng.choice(STYLES)}")
        fresh = check_rows(functions, desk, write_sentences(functions, desk, ideas, notes))
        if len(fresh) < len(ideas) / 10:
            raise ValueError(
                f"only {len(fresh)} of {len(ideas)} sentences passed the check. Are the functions "
                "clear from their names and docstrings, and is the teacher good enough?"
            )
        kept = without_twins([*kept, *fresh])
    return kept[:count]


def write_sentences(
    functions: Sequence[Function], desk: Desk, ideas: Sequence[Idea], notes: Sequence[str]
) -> list[Row]:
    about, extra = describe(functions), _notes(functions)
    questions = []
    for start in range(0, len(ideas), BATCH):
        part = zip(ideas[start : start + BATCH], notes[start : start + BATCH], strict=True)
        lines = [f"{n} | {note} | {idea}" for n, (idea, note) in enumerate(part, 1)]
        questions.append(
            (WRITER, WRITE.format(functions=about, notes=extra, lines="\n".join(lines)))
        )
    rows = []
    for number, answer in enumerate(desk.ask_all(questions)):
        part = ideas[number * BATCH : (number + 1) * BATCH]
        for n, (idea, text) in enumerate(zip(part, numbered(answer, len(part)), strict=True)):
            request = clean(re.sub(r'^"([^"]*)"$', r"\1", text or ""))
            if request.strip("-– "):
                note = notes[number * BATCH + n]
                rows.append(Row(request, idea.calls, idea.split, note))
    return rows


def ask_for_calls(
    functions: Sequence[Function], desk: Desk, requests: Sequence[str], batch: int = BATCH
) -> list[list[Call] | None]:
    """What the teacher takes the requests for. None where its answer is not a possible call."""
    about, extra = describe(functions), _notes(functions)
    questions = []
    for start in range(0, len(requests), batch):
        part = requests[start : start + batch]
        lines = [f"{n} | {' '.join(request.split())}" for n, request in enumerate(part, 1)]
        questions.append(
            (READER, READ.format(functions=about, notes=extra, lines="\n".join(lines)))
        )
    found: list[list[Call] | None] = []
    for number, answer in enumerate(desk.ask_all(questions)):
        part = requests[number * batch : (number + 1) * batch]
        for request, text in zip(part, numbered(answer, len(part)), strict=True):
            try:
                calls = settle(read(text or ""), functions, request)
                found.append(None if problem(calls, functions) else calls)
            except ValueError:
                found.append(None)
    return found


def check_rows(functions: Sequence[Function], desk: Desk, rows: Sequence[Row]) -> list[Row]:
    """Keep the rows whose request leads back to the same calls."""
    answers = ask_for_calls(functions, desk, [row.request for row in rows])
    kept = []
    for row, answer in zip(rows, answers, strict=True):
        if answer is None or problem(answer, functions, row.request):
            continue
        if same(answer, row.calls, functions):
            # The answer has the calls in the order of the sentence, which the draw did not know.
            kept.append(Row(row.request, connect(answer, functions), row.split, row.note))
    return kept


def settle(calls: Sequence[Call], functions: Sequence[Function], request: str) -> list[Call]:
    """The spelling of our own answers: text exactly as in the request, lists in a fixed order.

    An optional argument that is left open is left out, because nobody has to be asked for it.
    """
    known = {function.name: function for function in functions}
    settled = []
    for call in calls:
        given = dict(call.given)
        for param in known[call.name].params if call.name in known else ():
            value = given.get(param.name)
            if value is ... and not param.required:
                del given[param.name]
            elif isinstance(param.type, Text) and isinstance(value, str):
                given[param.name] = _as_written(value, request)
            elif isinstance(param.type, ListOf) and isinstance(value, list):
                items = [_as_written(v, request) if isinstance(v, str) else v for v in value]
                if param.type.item == Text():
                    items = sorted(items, key=lambda item: request.find(str(item)))
                elif isinstance(param.type.item, Choice):
                    items = [v for v in param.type.item.values if v in value] or value
                given[param.name] = items
        settled.append(Call(call.name, given))
    return settled


def _as_written(text: str, request: str) -> str:
    match = re.search(re.escape(text), request, re.IGNORECASE)
    return match[0] if match else text


# Wording


def wording(row: Row) -> frozenset[str]:
    """The letter triples of a request without its free texts and digits.

    "Play Queen!" and "play Abba" have the same wording.
    """
    text = row.request
    for call in row.calls:
        for value in call.given.values():
            for part in value if isinstance(value, list) else [value]:
                if isinstance(part, str):
                    text = text.replace(part, "*")
    text = re.sub(r"\d+", "#", text.casefold())
    text = " ".join(re.sub(r"[^\w*#]", " ", text).split())
    padded = f"  {text}  "
    return frozenset(padded[i : i + 3] for i in range(len(padded) - 2))


def likeness(left: frozenset[str], right: frozenset[str]) -> float:
    return len(left & right) / (len(left | right) or 1)


def without_twins(rows: Sequence[Row]) -> list[Row]:
    """Drop repetitions, and never test a wording that is also used for training.

    A test row with a twin among the training rows joins them, and takes its own twins along.
    """
    unique = {(row.request.casefold().strip(".!? "), write(row.calls)): row for row in rows}
    kept = list(unique.values())
    wordings = [wording(row) for row in kept]
    tests: dict[str, set[int]] = {}  # the test rows in which a letter triple occurs
    for number, row in enumerate(kept):
        if row.split == "test":
            for triple in wordings[number]:
                tests.setdefault(triple, set()).add(number)
    training = [number for number, row in enumerate(kept) if row.split != "test"]
    for number in training:  # this list grows on the way
        near: set[int] = set().union(*(tests.get(t, ()) for t in wordings[number]))
        for other in near:
            is_test = kept[other].split == "test"
            if is_test and likeness(wordings[number], wordings[other]) >= TWINS:
                kept[other] = replace(kept[other], split="train")
                training.append(other)
    return kept
