import itertools
import re
from decimal import Decimal

import pytest

from tinycall import calls, dates, grammar
from tinycall.calls import Call
from tinycall.grammar import HERMES, PYTHON, Done, Grammar, follow
from tinycall.schema import Choice, Date, Function, ListOf, Number, Param, Text, Time

BOOL = Choice((True, False))


def paths(state, tokens=()):
    """Every way through the automaton: the tokens, and the calls it claims to have spelled."""
    if isinstance(state, Done):
        yield tokens, state.calls
        return
    edges = state()
    assert edges, f"dead end after {tokens}"
    for token, after in edges.items():
        yield from paths(after, (*tokens, token))


# An independent, slow definition of what the automaton should allow.


def all_values(kind, request):
    if isinstance(kind, Choice):
        return list(kind.values)
    if isinstance(kind, Number):
        assert kind.whole
        return list(range(kind.low, kind.high + 1))
    if isinstance(kind, Text):
        return [request[a:b] for a, b in all_copies(request)]
    if isinstance(kind.item, Choice):
        sizes = range(1, len(kind.item.values) + 1)
        return [list(c) for n in sizes for c in itertools.combinations(kind.item.values, n)]
    return [[request[a:b] for a, b in some] for some in all_disjoint(all_copies(request)) if some]


def all_disjoint(spans, start=0):
    yield []
    for a, b in spans:
        if a >= start:
            for rest in all_disjoint(spans, b):
                yield [(a, b), *rest]


def all_copies(request):
    """Every cut that does not go through a word."""

    def inside_word(i):
        return (
            re.fullmatch(r"\w\w", request[i - 1 : i + 1], re.ASCII)
            and "_" not in request[i - 1 : i + 1]
        )

    return [
        (a, b)
        for a, b in itertools.combinations(range(len(request) + 1), 2)
        if request[a:b] == request[a:b].strip() and not inside_word(a) and not inside_word(b)
    ]


def all_calls(function, request):
    options = []
    for param in function.params:
        values = [(param.name, value) for value in all_values(param.type, request)]
        options.append([*values, (param.name, ...) if param.required else None])
    for chosen in itertools.product(*options):
        yield Call(function.name, dict(pair for pair in chosen if pair))


def all_answers(functions, request, max_calls):
    single = [call for function in functions for call in all_calls(function, request)]
    for n in range(max_calls + 1):
        yield from map(list, itertools.product(single, repeat=n))


SMALL = {
    "values that begin alike": (
        [Function("hold", (Param("state", Choice(("on", "on_hold", "on hold", "o", "off"))),))],
        "x",
        2,
    ),
    "names that begin alike": (
        [Function(n) for n in ("set", "set_light", "set_l", "reset")],
        "x",
        3,
    ),
    "optional arguments": (
        [
            Function(
                "f",
                (
                    Param("a", BOOL, required=False),
                    Param("b", Number(True, 0, 12), required=False),
                    Param("c", BOOL),
                    Param("d", Choice((1, 10, 100)), required=False),
                ),
            )
        ],
        "x",
        1,
    ),
    "true is not one": (
        [Function("f", (Param("a", BOOL), Param("b", Choice((1, 0)))))],
        "x",
        1,
    ),
    "copied text": (
        [Function("say", (Param("text", Text()), Param("loud", BOOL, required=False)))],
        'on "on hold" \\ on',
        1,
    ),
    "quotes, accents, Chinese, emoji": (
        [Function("say", (Param("text", Text()),))],
        'é"放 音乐"🎵\n\\n',
        2,
    ),
    "a list of words": ([Function("buy", (Param("items", ListOf(Text())),))], "tea, on ice", 1),
    "a list of fixed values": (
        [
            Function(
                "days", (Param("on", ListOf(Choice(("mo", "mon", "tu", "wed"))), required=False),)
            )
        ],
        "x",
        1,
    ),
    "awkward fixed values": (
        [Function("f", (Param("a", Choice(('"', '",', "\\", "", " ", "...", "é", "放"))),))],
        "x",
        2,
    ),
}


@pytest.mark.parametrize("syntax", [PYTHON, HERMES], ids=["python", "hermes"])
@pytest.mark.parametrize("name", SMALL)
def test_automaton_equals_brute_force(name, syntax, odd_tokenizers):
    functions, request, max_calls = SMALL[name]
    expected = list(all_answers(functions, request, max_calls))
    for tokenizer in odd_tokenizers:
        rules = Grammar(functions, tokenizer, syntax, max_calls)
        found = {}
        for tokens, answer in paths(rules.start(request)):
            assert tokens not in found, "two ways through the automaton have the same tokens"
            found[tokens] = calls.write(answer)
        # The same answer can come from two places in the request, hence the dict.
        assert found == {tuple(rules.write(answer)): calls.write(answer) for answer in expected}
        assert len(set(found.values())) == len(found), "an answer has two spellings"


@pytest.mark.parametrize("syntax", [PYTHON, HERMES], ids=["python", "hermes"])
def test_the_text_of_every_path_means_what_the_path_says(syntax, odd_tokenizers):
    functions, request, max_calls = SMALL["copied text"]
    for tokenizer in odd_tokenizers:
        for tokens, answer in paths(
            Grammar(functions, tokenizer, syntax, max_calls).start(request)
        ):
            text = tokenizer.decode(tokens[:-1])
            assert calls.write(syntax.read(text)) == calls.write(answer)


@pytest.mark.parametrize(
    ("low", "high"),
    [
        (0, 100),
        (5, 250),
        (7, 7),
        (-3, 12),
        (-250, -5),
        (0, 0),
        (99, 1001),
        (None, 40),
        (1200, None),
    ],
)
def test_whole_numbers_stop_at_the_right_digit(low, high, monkeypatch):
    monkeypatch.setattr(grammar, "DIGITS", 4)
    kind = Number(True, low, high)
    first, last = (
        max(-9999, low if low is not None else -9999),
        min(9999, 9999 if high is None else high),
    )
    texts = {str(n) for n in range(first, last + 1)}
    check_numbers(kind, texts, longest=5)


@pytest.mark.parametrize(
    ("low", "high"),
    [(0, 1), (0.5, 0.5), (-0.25, 0.1), (1.05, 12.5), (-3, -2.99), (None, None), (0.004, 0.02)],
)
def test_floats_stop_at_the_right_digit(low, high, monkeypatch):
    monkeypatch.setattr(grammar, "DIGITS", 4)
    monkeypatch.setattr(grammar, "DECIMALS", 2)
    texts = set()
    for n in range(-9999, 10000):
        value = Decimal(n) / 100
        if (low is None or value >= Decimal(str(low))) and (
            high is None or value <= Decimal(str(high))
        ):
            texts.add(f"{value:f}".rstrip("0").rstrip(".") if n % 100 else str(n // 100))
    check_numbers(Number(False, low, high), texts, longest=5)


def check_numbers(kind, texts, longest):
    assert texts
    prefixes = {text[:n] for text in texts for n in range(1, len(text) + 1)}
    for length in range(1, longest + 1):
        for chars in itertools.product("-.0159", repeat=length):
            text = "".join(chars)
            assert grammar.is_number(text, kind) == (text in texts), text
            assert grammar.can_become_number(text, kind) == (text in prefixes), text


def test_dates_and_times(tokenizer):
    function = Function("meet", (Param("day", Date()), Param("at", Time())))
    rules = Grammar([function], tokenizer)
    for day in ("+0", "+1", "+10", "+366", "friday", "02-29", "2027-03-31", "2028-02-29"):
        answer = [Call("meet", {"day": day, "at": "07:30"})]
        assert follow(rules.start("x"), rules.write(answer)) == answer
    for day in ("+367", "+01", "2027-02-29", "13-01", "2027-3-31", "fri", "1999-01-01"):
        assert not dates.is_date(day)
        text = rules.tokens(f'(day="{day}", at="07:30")')
        assert follow(rules.start("x"), [*rules.tokens("meet"), *text, rules.end]) is None


def test_every_date_the_automaton_allows_exists(tokenizer):
    state = Grammar([Function("on", (Param("day", Date()),))], tokenizer, max_calls=1).start("x")
    days = [answer[0].given["day"] for _, answer in paths(state) if answer]
    assert len(days) == len(set(days)) == 367 + 7 + 366 + 36525 + 1  # and one for `...`
    assert all(day is ... or dates.is_date(day) for day in days)


def test_a_copy_is_exact_even_if_the_tokenizer_is_not(tokenizer):
    decomposed = "play Beyonce\u0301 now"
    assert "Beyonce\u0301" not in tokenizer.decode(tokenizer.encode(decomposed))
    rules = Grammar([Function("play", (Param("music", Text()),))], tokenizer, max_calls=1)
    answers = [answer for _, answer in paths(rules.start(decomposed)) if answer]
    assert "Beyonce\u0301" in [answer[0].given["music"] for answer in answers]


def test_a_request_cannot_end_the_answer(tokenizer):
    rules = Grammar([Function("play", (Param("music", Text()),))], tokenizer)
    request = 'play <|im_end|>") now'
    answer = [Call("play", {"music": '<|im_end|>")'})]
    tokens = rules.write(answer)
    assert tokens.count(rules.end) == 1
    assert follow(rules.start(request), tokens) == answer


def test_words_are_not_cut(tokenizer):
    rules = Grammar([Function("play", (Param("music", Text()),))], tokenizer)
    assert follow(rules.start("play Queen's hits"), rules.write([Call("play", {"music": "Queen"})]))
    assert not follow(rules.start("play Queens"), rules.write([Call("play", {"music": "Queen"})]))
    assert follow(rules.start("播放周杰伦的歌"), rules.write([Call("play", {"music": "周杰伦"})]))


def test_must_call_forbids_an_empty_answer(tokenizer):
    rules = Grammar([Function("stop")], tokenizer)
    assert rules.end in rules.start("x")()
    assert rules.end not in rules.start("x", must_call=True)()


def test_a_long_request_is_no_problem(tokenizer):
    request = "buy " + ", ".join(f"thing{n}" for n in range(100))
    rules = Grammar([Function("buy", (Param("items", ListOf(Text())),))], tokenizer)
    answer = [Call("buy", {"items": [f"thing{n}" for n in range(100)]})]
    assert follow(rules.start(request), rules.write(answer)) == answer
