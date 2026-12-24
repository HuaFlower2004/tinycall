import random

import pytest
from conftest import EXAMPLES, ROOT
from tiny import FUNCTIONS, make_rows

from tinycall.calls import read, write
from tinycall.data import Row, load, wording
from tinycall.grammar import Grammar
from tinycall.schema import from_python, load_functions
from tinycall.train import check
from tinycall.vary import Swapper, join, vary


@pytest.mark.parametrize("name", EXAMPLES)
def test_sentences_with_swapped_names_are_still_possible(name, tokenizer):
    functions = load_functions(ROOT / "examples" / f"{name}.py")
    rows = load(ROOT / "examples" / f"{name}.data.jsonl", functions)
    swap, grammar = Swapper(rows, functions, random.Random(0)), Grammar(functions, tokenizer)
    new = [swap(row, 1.0) for row in rows]
    changed = [row for row, before in zip(new, rows, strict=True) if row.request != before.request]
    assert len(changed) > 300
    for row in changed[:300]:
        check(row, grammar)


def test_swapped_names_change_request_and_call_together():
    rows = make_rows()
    swap = Swapper(rows, FUNCTIONS, random.Random(0))
    seen = set()
    for _ in range(30):
        for row in rows:
            new = swap(row, 1.0)
            assert wording(new) == wording(row)
            for call in new.calls:
                if call.name == "play":
                    assert call.given["music"] in new.request
                    seen.add((row.request.split()[0], call.given["music"]))
            if not row.calls or row.calls[0].name == "set_light":
                assert new.request == row.request
    assert len(seen) > 20
    assert ("play", "周杰伦") in seen


def test_swapping_leaves_ambiguous_places_alone():
    def buy(items: list[str]):
        pass

    functions = [from_python(buy)]
    rows = [
        Row("buy milk and oat milk", read("buy(items=['milk', 'oat milk'])")),
        Row("get tea and rice", read("buy(items=['tea', 'rice'])")),
        Row("get jam and plums", read("buy(items=['jam', 'plums'])")),
    ]
    swap = Swapper(rows, functions, random.Random(3))
    for _ in range(200):
        for row in rows:
            new = swap(row, 1.0)
            assert all(item in new.request for item in new.calls[0].given["items"])
            assert len(set(new.calls[0].given["items"])) == 2


@pytest.mark.parametrize("name", EXAMPLES)
def test_joined_sentences_ask_for_both(name, tokenizer):
    functions = load_functions(ROOT / "examples" / f"{name}.py")
    rows = load(ROOT / "examples" / f"{name}.data.jsonl", functions)
    grammar, rng = Grammar(functions, tokenizer), random.Random(0)
    joined = 0
    while joined < 200:
        first, second = rng.choices(rows, k=2)
        if new := join(first, second, rng):
            assert new.request.startswith(first.request)
            assert new.request.endswith(second.request)
            assert write(new.calls) == write([*first.calls, *second.calls])
            check(new, grammar)
            joined += 1


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        (
            "play Queen",
            "stop the music",
            {"play Queen. stop the music", "play Queen, stop the music"},
        ),
        ("play Queen!", "hello", {"play Queen! hello"}),
        ("放点爵士", "关灯", {"放点爵士。关灯", "放点爵士，关灯"}),
        ("放点爵士。", "关灯", {"放点爵士。关灯"}),
        ("play Queen", "关灯", {None}),
        ("turn on the light", "it is cold in the hall", {None}),
        ("play Queen", "Play Queen", {None}),
    ],
)
def test_what_goes_together(first, second, expected):
    calls = {
        "play Queen": "play(music='Queen')",
        "Play Queen": "play(music='Queen')",
        "play Queen!": "play(music='Queen')",
        "turn on the light": "set_light(room=..., on=True)",
    }
    rows = [Row(text, read(calls.get(text, "no_call"))) for text in (first, second)]
    found = set()
    for seed in range(20):
        new = join(*rows, random.Random(seed))
        found.add(new and new.request)
    assert found == expected


def test_an_epoch_has_the_wanted_shares():
    rows = make_rows()
    swapper = Swapper(rows, FUNCTIONS, random.Random(0))
    assert vary(rows, swapper, 0.0, 0.0) == rows
    known = {row.request for row in rows}
    longer = 0
    for _ in range(50):
        new = vary(rows, swapper, 0.0, 0.5)
        assert len(new) == len(rows)
        longer += sum(row.request not in known for row in new)
    assert 0.3 < longer / (50 * len(rows)) < 0.5  # some pairs do not go together
