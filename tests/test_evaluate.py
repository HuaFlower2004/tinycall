import pytest
from conftest import ROOT

from tinycall.calls import read
from tinycall.data import Row
from tinycall.evaluate import Rate, explain, score, show
from tinycall.schema import load_functions

HOME = load_functions(ROOT / "examples" / "home.py")
LIGHT = "set_light(room='hall', on=True)"


@pytest.mark.parametrize(
    ("hits", "total", "low", "high"),
    [
        (0, 10, 0.0, 0.2775),
        (5, 10, 0.2366, 0.7634),
        (10, 10, 0.7225, 1.0),
        (81, 100, 0.7222, 0.8749),
    ],
)
def test_wilson_interval(hits, total, low, high):
    assert Rate(hits, total).interval == pytest.approx((low, high), abs=5e-4)


@pytest.mark.parametrize(
    ("right", "answer", "mistake"),
    [
        ("no_call", "stop_music()", "called a function although none fits"),
        ("stop_music()", "no_call", "called nothing"),
        ("stop_music()", "stop_music(); stop_music()", "wrong number of calls"),
        ("stop_music()", "play(music='x')", "wrong function"),
        ("play(music=...)", "play(music='x')", "made up something that was not said"),
        ("play(music='x')", "play(music=...)", "asked for something that was said"),
        ("play(music='x')", "play(music='y')", "wrong value: text"),
        ("play(music='x')", "play(music='x', volume=5)", "optional argument too many or too few"),
        ("play(music='x', volume=9)", "play(music='x', volume=5)", "wrong value: number"),
        (LIGHT, "set_light(room='hall', on=False)", "wrong value: true or false"),
        (LIGHT, "set_light(room='office', on=True)", "wrong value: fixed value"),
        ("set_alarm(at='07:00')", "set_alarm(at='19:00')", "wrong value: time"),
        (
            "add_to_shopping_list(items=['a'])",
            "add_to_shopping_list(items=['b'])",
            "wrong value: list",
        ),
    ],
)
def test_mistakes_have_names(right, answer, mistake):
    row = Row("request", read(right))
    assert explain(row, read(answer), HOME) == mistake
    report = score([row], [read(answer)], HOME)
    assert (report.exact.hits, report.mistakes) == (0, {mistake: 1})


def test_score():
    rows = [
        Row("a", read("play(music='x', volume=9)")),
        Row("b", read("set_light(room='hall', on=True); stop_music()")),
        Row("c", []),
        Row("d", []),
        Row("e", [], others=[read("stop_music()")]),
        Row("f", read("play(music=...)")),
    ]
    answers = [
        read("play(music='X', volume=8)"),
        read("stop_music(); set_light(room='hall', on=True)"),
        [],
        read("stop_music()"),
        read("stop_music()"),
        None,
    ]
    report = score(rows, answers, HOME)
    assert (report.exact.hits, report.exact.total) == (3, 6)
    assert (report.names.hits, report.names.total) == (4, 6)
    # A request with a second right answer says nothing about false calls.
    assert (report.false_calls.hits, report.false_calls.total) == (1, 2)
    assert (report.functions["play"].hits, report.functions["play"].total) == (0, 2)
    assert (report.arguments["number"].hits, report.arguments["text"].hits) == (0, 1)
    assert report.mistakes["not a valid call"] == 1
    text = show(report)
    assert "exactly right      3/6  50% (19% to 81%)" in text
    assert "said play(music='X', volume=8), right would be play(music='x', volume=9)" in text
