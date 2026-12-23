import json
import random
import re

import pytest
from conftest import EXAMPLES, ROOT

from tinycall.calls import problem, read, same, write
from tinycall.data import (
    INVENTOR,
    READER,
    TWINS,
    WRITER,
    Row,
    ask_for_calls,
    clean,
    likeness,
    load,
    numbered,
    save,
    settle,
    without_twins,
    wording,
    write_rows,
)
from tinycall.schema import load_functions
from tinycall.teachers import Desk
from tinycall.templates import write_from_templates

HOME = load_functions(ROOT / "examples" / "home.py")
WORDS = """amber birch cloud delta ember flint grove haven ivory jolly kite lemon maple north
olive""".split()


class Scripted:
    """A teacher that remembers what its sentences mean, and sometimes writes a wrong one."""

    name = "scripted"
    parallel = 3

    def __init__(self, lies=0.0, seed=0):
        self.meaning = {}
        self.lies = lies
        self.wrong = set()
        self.rng = random.Random(seed)
        self.asked = []

    def ask(self, system, prompt):
        self.asked.append(system)
        if system == INVENTOR:
            return self.invent(prompt)
        lines = re.findall(r"^(\d+) \| (.*)$", prompt, re.MULTILINE)
        if system == WRITER:
            return "Sure!\n" + "\n".join(f"{n} | {self.write(line)}" for n, line in lines)
        assert system == READER
        return "\n".join(f"{n} | {self.meaning.get(line, 'no_call')}" for n, line in lines)

    def invent(self, prompt):
        name = re.search(r"an argument called (\w+)", prompt)[1]
        if name == "days":
            return '[["monday"], ["saturday", "sunday"], ["someday"], "monday"]'
        if name in ("minutes", "celsius"):
            return "Here you are: [5, 10, 25, 90]"
        return json.dumps([f"{a.title()} {b}" for a in WORDS[:6] for b in WORDS[6:]])

    def write(self, line):
        _style, call = line.split(" | ")
        chance = self.rng.random()
        if chance < 0.02:
            return "-"
        said = re.findall(r'"([A-Z][a-z]+ [a-z]+)"', call)
        words = [*self.rng.choices(WORDS, k=6), *said, str(self.rng.randrange(10**6))]
        sentence = " ".join(words).lower()
        self.meaning[sentence] = "no_call" if call.startswith("no_call:") else call
        if self.rng.random() < self.lies:
            self.meaning[sentence] = "stop_music()" if call != "stop_music()" else "no_call"
            self.wrong.add(sentence)
        return f'"{sentence}"'


def test_rows_mean_what_they_say_and_lies_are_dropped(tmp_path):
    teacher = Scripted(lies=0.2)
    rows = write_rows(HOME, Desk(teacher, tmp_path / "a.sqlite"), 300, ["English", "Chinese"])
    assert len(rows) == 300
    assert not teacher.wrong & {row.request for row in rows}
    for row in rows:
        assert problem(row.calls, HOME, row.request) is None
        assert same(row.calls, read(teacher.meaning[row.request]), HOME)
    assert {row.split for row in rows} == {"train", "test"}
    assert {row.note.split(";")[0] for row in rows} == {"English", "Chinese"}
    # Free texts are written small in the sentences, so they have to be small in the calls.
    assert any("amber" in write(row.calls) for row in rows)
    assert not any("Amber" in write(row.calls) for row in rows)


def test_a_second_run_asks_nothing(tmp_path):
    first = Desk(Scripted(), tmp_path / "a.sqlite")
    rows = write_rows(HOME, first, 60)
    assert first.asked > 0
    again = Desk(Scripted(seed=9), tmp_path / "a.sqlite", budget=0)
    assert write_rows(HOME, again, 60) == rows
    assert again.asked == 0


def test_a_teacher_that_understands_nothing_is_reported(tmp_path):
    with pytest.raises(ValueError, match=r"only \d+ of 60 sentences passed the check"):
        write_rows(HOME, Desk(Scripted(lies=1.0)), 50)


def test_numbered_lines_survive_a_chatty_teacher():
    text = "Here they are:\n1 | first\n 2: second | half \n4) fourth\n\nHope this helps!"
    assert numbered(text, 5) == ["first", "second | half", None, "fourth", None]


def test_impossible_answers_become_none():
    class Fixed(Scripted):
        def ask(self, system, prompt):
            lines = ["play(music='x')", "fly(to='moon')", "what?", "play(volume=900, music='x')"]
            return "\n".join(f"{n} | {line}" for n, line in enumerate(lines, 1))

    answers = ask_for_calls(HOME, Desk(Fixed()), ["play x", "a", "b", "c", "d"])
    assert [a and write(a) for a in answers] == ["play(music='x')", None, None, None, None]


def test_settle_uses_the_words_of_the_request():
    request = "Buy OAT milk, rice and Tea; every sunday or monday wake me at 7"
    calls = read(
        "add_to_shopping_list(items=['tea', 'oat milk']); "
        "set_alarm(at='07:00', days=['sunday', 'monday'])"
    )
    assert write(settle(calls, HOME, request)) == (
        "add_to_shopping_list(items=['OAT milk', 'Tea']); "
        "set_alarm(at='07:00', days=['monday', 'sunday'])"
    )


def test_an_optional_argument_that_is_left_open_is_left_out():
    calls = read("set_light(room=..., on=True, brightness=...)")  # "dim the light", says a teacher
    assert write(settle(calls, HOME, "dim the light")) == "set_light(room=..., on=True)"


def make(request, calls="no_call", split="train"):
    return Row(request, read(calls), split)


def test_wording_ignores_names_and_numbers():
    queen = make("Play Queen!", "play(music='Queen')")
    abba = make("play Abba", "play(music='Abba')")
    assert wording(queen) == wording(abba)
    assert likeness(wording(queen), wording(make("stop the music"))) < 0.2
    assert wording(make("timer 5 min")) == wording(make("Timer 25 min"))


def test_a_known_wording_is_never_tested():
    rows = [
        make("play Queen", "play(music='Queen')"),
        make("Play Abba!", "play(music='Abba')", "test"),
        make("I would love to hear some Abba now", "play(music='Abba')", "test"),
        make("play Queen.", "play(music='Queen')"),
    ]
    kept = without_twins(rows)
    assert [(row.request, row.split) for row in kept] == [
        ("play Queen.", "train"),
        ("Play Abba!", "train"),
        ("I would love to hear some Abba now", "test"),
    ]


def test_the_twin_of_a_twin_is_not_tested_either():
    chain = [
        ("please turn on the lamp in the hall", "train"),
        ("please turn on the lamp in the hall right now", "test"),
        ("turn on the lamp in the hall right now okay", "test"),
        ("it is dark", "test"),
    ]
    rows = [Row(text, [], split) for text, split in chain]
    first, _, third, _ = map(wording, rows)
    assert likeness(first, third) < TWINS  # only the sentence between them connects the two
    assert [row.split for row in without_twins(rows)] == ["train", "train", "train", "test"]
    assert without_twins(without_twins(rows)) == without_twins(rows)


def test_files_are_readable_and_survive_a_round_trip(tmp_path):
    rows = [
        Row("放点 Björk", read("play(music='Björk')"), "test", "Chinese; short"),
        Row("ring at 5", read("set_alarm(at='05:00')"), others=[read("set_alarm(at='17:00')"), []]),
    ]
    path = tmp_path / "数据.jsonl"
    save(rows, path)
    text = path.read_text(encoding="utf-8")
    assert '{"request": "放点 Björk", "calls": "play(music=\'Björk\')", "split": "test"' in text
    assert load(path, HOME) == rows


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("{", r"x.jsonl:2: Expecting"),
        ('{"request": "a"}', r'x.jsonl:2: a line needs "request" and "calls"'),
        ('["a"]', r'x.jsonl:2: a line needs "request" and "calls"'),
        ('{"request": " ", "calls": "no_call"}', "x.jsonl:2: the request is empty"),
        ('{"request": "a", "calls": "play(a)"}', r"x.jsonl:2: 'play\(a\)' is not a call"),
        ('{"request": "a", "calls": "fly()"}', "x.jsonl:2: there is no function fly"),
        (
            '{"request": "a", "calls": "play(music=\'b\')"}',
            "x.jsonl:2: play: music is 'b', which is not",
        ),
    ],
)
def test_mistakes_in_a_file_are_found_by_line(tmp_path, line, message):
    path = tmp_path / "x.jsonl"
    path.write_text('{"request": "stop", "calls": "stop_music()"}\n' + line, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load(path, HOME)


def test_clean_repairs_half_characters():
    assert clean(" play \ud83c now\n") == "play ? now"


@pytest.mark.parametrize("name", EXAMPLES)
def test_templates_need_no_teacher(name):
    functions = load_functions(ROOT / "examples" / f"{name}.py")
    rows = write_from_templates(functions, 400)
    assert len(rows) == 400
    assert rows == write_from_templates(functions, 400)
    assert all(problem(row.calls, functions, row.request) is None for row in rows)
    called = {call.name for row in rows for call in row.calls}
    assert called == {function.name for function in functions}
    assert 0.1 < sum(not row.calls for row in rows) / 400 < 0.3
    assert any(call.missing for row in rows for call in row.calls)


def test_templates_give_what_a_tiny_set_of_functions_has(tmp_path):
    path = tmp_path / "one.py"
    path.write_text("def stop(): 'Stop.'", encoding="utf-8")
    rows = write_from_templates(load_functions(path), 1000)
    assert 20 < len(rows) < 200
