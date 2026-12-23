import random
from collections import Counter

import pytest
from conftest import EXAMPLES, ROOT

from tinycall.calls import problem, write
from tinycall.sample import SHARES, Sampler, needs_pool, pool_key, redraw_digits
from tinycall.schema import Function, ListOf, Number, Param, Text, load_functions

TEXTS = [3 * letter for letter in "abcdefghijklmnopqrst"]


def make_sampler(name, seed=0):
    functions = load_functions(ROOT / "examples" / f"{name}.py")
    params = [p for f in functions for p in f.params if needs_pool(p.type)]
    pools = {}
    for param in params:
        if param.type in (Text(), ListOf(Text())):
            pools[pool_key(param)] = TEXTS
        else:
            pools[pool_key(param)] = [3, 7] if isinstance(param.type, Number) else [["monday"]]
    return functions, Sampler(functions, pools, random.Random(seed))


@pytest.mark.parametrize("name", EXAMPLES)
def test_every_draw_is_a_possible_answer(name):
    functions, sampler = make_sampler(name)
    seen = set()
    for _ in range(3000):
        idea = sampler.draw()
        assert problem(idea.calls, functions, " ".join(TEXTS)) is None
        assert bool(idea.hint) == (idea.calls == [])
        assert any(call.missing for call in idea.calls) == (idea.kind == "missing")
        seen.update(call.name for call in idea.calls)
    assert seen == {function.name for function in functions}


def test_shares_and_the_number_of_calls():
    _, sampler = make_sampler("home")
    ideas = [sampler.draw() for _ in range(4000)]
    kinds = Counter(idea.kind for idea in ideas)
    for kind, share in SHARES.items():
        assert kinds[kind] / 4000 == pytest.approx(share, abs=0.03)
    several = Counter(len(idea.calls) for idea in ideas if idea.kind == "several")
    assert set(several) == {2, 3}
    assert several[2] > 3 * several[3]


def test_test_sentences_have_their_own_texts():
    _, sampler = make_sampler("git")
    for split, expected in (("test", TEXTS[:4]), ("train", TEXTS[4:])):
        written = write(call for _ in range(2000) for call in sampler.draw(split).calls)
        assert [text for text in TEXTS if text in written] == expected


def test_a_function_without_required_arguments_is_never_incomplete():
    sampler = Sampler([Function("stop"), Function("go", (Param("far", Number(True), False),))], {})
    assert all(idea.kind != "missing" for idea in (sampler.draw() for _ in range(500)))


@pytest.mark.parametrize("text", ["A-10293", "#4821", "ORD 555", "20261103887"])
def test_codes_get_new_digits_and_keep_their_form(text):
    rng = random.Random(1)
    drawn = {redraw_digits(text, rng) for _ in range(50)}
    assert len(drawn) > 40
    assert all(len(new) == len(text) for new in drawn)
    assert {"".join("0" if c.isdigit() else c for c in new) for new in drawn} == {
        "".join("0" if c.isdigit() else c for c in text)
    }


@pytest.mark.parametrize("text", ["Blink-182 live", "release/1.9", "main.py", "Summer of 69", "v2"])
def test_names_with_digits_stay_as_they_are(text):
    assert redraw_digits(text, random.Random(1)) == text
