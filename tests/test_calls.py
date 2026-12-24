import json
from datetime import date, time, timedelta

import pytest
from conftest import EXAMPLES, ROOT

from tinycall import dates
from tinycall.calls import Call, connect, problem, read, same, write
from tinycall.schema import Function, Param, Text, from_python, load_functions
from tinycall.words import stands_in

HOME = load_functions(ROOT / "examples" / "home.py")
SUPPORT = load_functions(ROOT / "examples" / "support.py")


@pytest.mark.parametrize(
    "text",
    [
        "no_call",
        "stop_music()",
        "set_light(room='hall', on=False); stop_music()",
        'play(music="Guns N\' Roses", volume=30)',
        "play(music='a \"b\" \\\\ 周杰伦 é')",
        "set_light(room=..., on=True)",
        "set_alarm(at='07:30', days=['monday', 'friday'])",
        "set_temperature(room='hall', celsius=-2.5)",
    ],
)
def test_read_and_write_are_inverse(text):
    assert write(read(text)) == text


def test_what_people_see_has_double_quotes():
    call = Call("play", {"music": 'the "best" of Björk', "volume": 30})
    assert str(call) == 'play(music="the \\"best\\" of Björk", volume=30)'
    assert str(Call("set_light", {"room": ..., "on": False})) == "set_light(room=..., on=False)"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "play",
        "play('Queen')",
        "play(**x)",
        "x = 1",
        "play(music=open('f'))",
        "a.b()",
        "play(",
        "1",
        "\0",
    ],
)
def test_read_refuses_everything_else(text):
    with pytest.raises(ValueError, match="is not a call like"):
        read(text)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("play(music='Queen')", None),
        ("play(music='queen')", "music is 'queen', which is not in the request"),
        ("sing(song='Queen')", "there is no function sing"),
        ("play(artist='Queen')", "play has no argument artist"),
        (
            "play(music='Queen', volume=101)",
            "volume should be a whole number from 0 to 100, not 101",
        ),
        ("play(music='Queen', volume=True)", "volume should be a whole number"),
        ("play(music='Queen', volume=...)", "play does not need volume, so leave it out"),
        ("play(volume=3)", "play needs music; write music=... if nobody said it"),
        ("set_light(room='attic', on=True)", "room should be one of 'kitchen'"),
        ("set_light(room='hall', on=1)", "on should be one of True, False, not 1"),
        ("set_alarm(at='7:30')", "at should be a time like '18:30', not '7:30'"),
        ("set_alarm(at='07:30', days=[])", "days should be a list"),
        ("add_to_shopping_list(items=['play', 'milk'])", "items is 'milk', which is not"),
    ],
)
def test_problems_are_explained(text, message):
    found = problem(read(text), HOME, "play Queen")
    assert found is None if message is None else message in found


@pytest.mark.parametrize(
    ("left", "right", "equal"),
    [
        ("start_timer(minutes=5)", "start_timer(minutes=5, label=None)", True),
        ("play(music='nina  simone')", "play(music='Nina Simone')", True),
        ("play(music='Nina')", "play(music='Nina Simone')", False),
        ("stop_music(); play(music='a')", "play(music='a'); stop_music()", True),
        ("stop_music(); stop_music()", "stop_music()", False),
        (
            "set_temperature(room='hall', celsius=21)",
            "set_temperature(room='hall', celsius=21.0)",
            True,
        ),
        ("set_light(room='hall', on=True)", "set_light(room='hall', on=1)", False),
        ("set_light(room='hall', on=True)", "set_light(room=..., on=True)", False),
        ("no_call", "stop_music()", False),
        ("add_to_shopping_list(items=['a', 'b'])", "add_to_shopping_list(items=['b', 'a'])", True),
        ("unknown(x=1)", "unknown(x=1)", True),
    ],
)
def test_same(left, right, equal):
    assert same(read(left), read(right), HOME) == equal


def test_the_same_day_can_be_written_in_two_ways():
    today = date(2026, 12, 24)  # a Thursday
    answers = [
        read(f"change_delivery_day(order='A', day='{day}')")
        for day in ("+1", "friday", "2026-12-25")
    ]
    assert same(answers[0], answers[1], SUPPORT, today)
    assert same(answers[1], answers[2], SUPPORT, today)
    assert not same(answers[0], answers[1], SUPPORT, date(2026, 12, 23))


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("+0", "2026-12-24"),
        ("+8", "2027-01-01"),
        ("friday", "2026-12-25"),
        ("thursday", "2026-12-31"),
        ("12-24", "2026-12-24"),
        ("01-08", "2027-01-08"),
        ("02-29", "2028-02-29"),
        ("2030-05-06", "2030-05-06"),
    ],
)
def test_dates(value, expected):
    assert dates.resolve(value, date(2026, 12, 24)).isoformat() == expected


def test_people_see_real_dates():
    tomorrow = date.today() + timedelta(days=1)
    (call,) = connect(read("change_delivery_day(order='A-1', day='+1')"), SUPPORT)
    assert call.arguments == {"order": "A-1", "day": tomorrow.isoformat()}
    assert str(call) == f'change_delivery_day(order="A-1", day="{tomorrow}")'
    (call,) = connect(read("change_delivery_day(order='A-1', day=...)"), SUPPORT)
    assert str(call) == 'change_delivery_day(order="A-1", day=...)'


def test_a_call_runs_the_function():
    def meet(day: date, at: time, who: list[str], where: str | None, loud: bool = False):
        return day, at, who, where, loud

    function = from_python(meet)
    (call,) = connect(read("meet(at='07:30', day='2027-01-08', who=['Ann'])"), [function])
    assert list(call.given) == ["day", "at", "who"]
    assert str(call) == 'meet(day="2027-01-08", at="07:30", who=["Ann"])'
    assert call() == (date(2027, 1, 8), time(7, 30), ["Ann"], None, False)

    (open_call,) = connect(read("meet(day=..., at='07:30', who=['Ann'])"), [function])
    assert open_call.missing == ["day"]
    assert open_call.arguments == {"at": "07:30", "who": ["Ann"]}
    with pytest.raises(ValueError, match="meet still needs day"):
        open_call()


@pytest.mark.parametrize(
    "path", sorted((ROOT / "benchmarks" / "tests").glob("*.jsonl")), ids=lambda p: p.stem
)
def test_labels_of_the_benchmarks_are_possible_answers(path):
    functions = load_functions(ROOT / "examples" / f"{path.name.split('.')[0]}.py")
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        assert problem(read(row["calls"]), functions, row["request"]) is None, row


def test_every_example_has_tests():
    names = {path.name.split(".")[0] for path in (ROOT / "benchmarks" / "tests").glob("*.jsonl")}
    assert names == set(EXAMPLES)


@pytest.mark.parametrize(
    ("text", "request_text", "expected"),
    [
        ("cat", "a cat sat", True),
        ("cat", "concatenate", False),
        ("cat", "concatenate the cat", True),
        ("o'clock", "five o'clock", True),
        ("A-10", "order A-10293", False),
        ("周杰伦", "播放周杰伦的歌", True),
        ("Beyonce", "play Beyonce\u0301", False),
        ("", "anything", False),
    ],
)
def test_only_whole_words_can_be_copied(text, request_text, expected):
    assert stands_in(text, request_text) is expected
    rules = [Function("f", (Param("x", Text()),))]
    assert (problem([Call("f", {"x": text})], rules, request_text) is None) is expected
