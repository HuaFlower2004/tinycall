"""Training sentences without a teacher: names of functions and arguments, stuck together.

This needs no model, no key and no network, and the result shows it. A model trained on it follows
requests that sound like the function names and little else. Use it to try things out.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from datetime import date
from typing import Any

from tinycall.calls import Call, connect, problem
from tinycall.data import Row, settle, without_twins
from tinycall.sample import Idea, Sampler, needs_pool, pool_key
from tinycall.schema import Choice, Date, Function, ListOf, Number, Param, Text, Time

ORDERS = [
    "{do} {what}",
    "{do} {what}",
    "please {do} {what}",
    "{do} {what} please",
    "can you {do} {what}?",
    "could you {do}, {what}?",
    "I want to {do}: {what}",
    "I'd like to {do} {what}",
    "{what}, {do}",
    "hey, {do} {what}",
    "{do} now, {what}",
    "{do}. {what}.",
]

TEXTS = """Anna|Ben Miller|Chen Wei|Dr. Okafor|Maria|Zoë|Queen|Nina Simone|Yellow Submarine|jazz|
blue shirt|running shoes|wool scarf|coffee mug|desk lamp|milk|eggs|brown rice|olive oil|apples|
main|develop|feature/login|fix/typo|release-2.4|old-ideas|README.md|src/app.py|notes.txt|data.csv|
fix the login page|update the docs|first draft|remove dead code|call the dentist|water the plants|
A-10293|B-77120|R-5521|XK-4408|SAVE20|WELCOME5|12 Mill Lane, Leeds|5 Harbour Street|Lisbon|Oslo|
New York|anna@example.com|ben.m@example.org|office@example.net|homework|pasta|project X|budget 2027|
the red one|Room 12|garden|laundry|meeting notes|Monday report|chapter three|team lunch|green tea"""

OTHERS = """what's the weather like tomorrow?|tell me a joke|how are you?|thank you so much|
who won the match yesterday?|translate good morning into French|what is the capital of Peru?|
order a pizza|book a table for two|call my mother|send a message to Tom|how old is the moon?|
that was not what I meant|never mind|good night|you are great|this is annoying|
what time is it in Tokyo?|how do I get to the station?|read me the news|write a poem about autumn|
what is 17 times 23?|find a cheap flight to Rome|why is the sky blue?|recommend a good book|
what can you do?|are you a robot?|I am bored|my knee hurts|hello|ok|I changed my mind|
how many calories does a banana have?|when does the shop open?|is it going to rain?|
show me pictures of cats|what does this error mean?|can dogs eat grapes?|I lost my keys|
start the car|feed the fish|print this page|take a photo|turn into a pumpkin|buy me a boat"""

ABOUT = [
    "what does {do} mean?",
    "I already did {do}",
    "don't {do}",
    "how often did I {do} today?",
    "who told you to {do}?",
    "is it a good idea to {do}?",
]


def write_from_templates(functions: Sequence[Function], count: int, seed: int = 0) -> list[Row]:
    rng = random.Random(seed)
    texts = _split(TEXTS)
    pools: dict[str, Sequence[Any]] = {
        pool_key(p): rng.sample(texts, len(texts)) if _wants_text(p) else ()
        for f in functions
        for p in f.params
        if needs_pool(p.type)
    }
    sampler = Sampler(functions, pools, rng)
    rows: list[Row] = []
    for _ in range(20):  # few functions with few arguments do not have a thousand sentences
        ideas = [sampler.draw("test" if rng.random() < 0.15 else "train") for _ in range(count)]
        made = [make for idea in ideas if (make := _write(idea, functions, rng))]
        rows = without_twins([*rows, *made])
        if len(rows) >= count:
            break
    return rows[:count]


def _split(block: str) -> list[str]:
    return block.replace("\n", "").split("|")


def _wants_text(param: Param) -> bool:
    return param.type in (Text(), ListOf(Text()))


def _write(idea: Idea, functions: Sequence[Function], rng: random.Random) -> Row | None:
    if idea.kind == "no_call":
        name = rng.choice(functions).name
        about = rng.choice(ABOUT).format(do=_words(name)) if rng.random() < 0.3 else ""
        return Row(about or rng.choice(_split(OTHERS)), [], idea.split, "templates")
    known = {function.name: function for function in functions}
    parts = [_sentence(call, known[call.name], rng) for call in idea.calls]
    request = rng.choice([" and ", ", then ", " and also "]).join(parts)
    if rng.random() < 0.3:
        request = request.lower() if not _has_text(idea.calls, functions) else request.rstrip(".?")
    calls = settle(idea.calls, functions, request)
    if problem(calls, functions, request):
        return None
    return Row(request, connect(calls, functions), idea.split, "templates")


def _has_text(calls: Sequence[Call], functions: Sequence[Function]) -> bool:
    known = {(f.name, p.name): p for f in functions for p in f.params}
    return any(_wants_text(known[call.name, name]) for call in calls for name in call.given)


def _sentence(call: Call, function: Function, rng: random.Random) -> str:
    said = [
        _argument(param, call.given[param.name], rng)
        for param in function.params
        if call.given.get(param.name, ...) is not ...
    ]
    if rng.random() < 0.3:
        rng.shuffle(said)
    text = rng.choice(ORDERS if said else ["{do}", "please {do}", "{do} now", "can you {do}?"])
    return text.format(do=_words(function.name), what=rng.choice([" ", ", "]).join(said))


def _argument(param: Param, value: Any, rng: random.Random) -> str:
    name, kind = _words(param.name), param.type
    if isinstance(kind, Choice) and isinstance(value, bool):
        if name in ("on", "enabled"):
            return "on" if value else "off"
        return name if value else f"no {name}"
    if isinstance(value, list):
        said = [_words(v) if isinstance(kind.item, Choice) else str(v) for v in value]
        said = [", ".join(said[:-1]), said[-1]] if len(said) > 1 else said
        spoken = " and ".join(said)
    elif isinstance(kind, Date):
        return _day(value)
    elif isinstance(kind, Time):
        hour, minute = int(value[:2]), value[3:]
        half = f"{(hour - 1) % 12 + 1}:{minute} {'am' if hour < 12 else 'pm'}"
        return "at " + rng.choice([half, half.replace(":00", ""), value])
    elif isinstance(kind, Number):
        spoken = f"{value:g}" if isinstance(value, float) else str(value)
    else:
        spoken = _words(value) if isinstance(kind, Choice) else value
    return rng.choice([spoken, spoken, f"{name} {spoken}", f"{name}: {spoken}"])


def _day(value: str) -> str:
    if value.startswith("+"):
        days = int(value)
        return {0: "today", 1: "tomorrow"}.get(days, f"in {days} days")
    if "-" not in value:
        return f"on {value}"
    if len(value) == len("03-31"):
        return f"on {date.fromisoformat(f'2028-{value}'):%B %d}"
    return f"on {date.fromisoformat(value):%B %d, %Y}"


def _words(name: Any) -> str:
    return str(name).replace("_", " ").strip()
