import sys
from pathlib import Path

import pytest
import tiny

BENCHMARKS = Path(__file__).parent.parent / "benchmarks"


@pytest.fixture
def benchmarks(monkeypatch):
    """The scripts there are no package, so Python has to be told where they are."""
    monkeypatch.syspath_prepend(BENCHMARKS)
    import many
    import run
    import tables

    return many, run, tables


@pytest.mark.parametrize("constrained", [True, False], ids=["grammar", "free"])
def test_many_requests_at_once_get_the_same_answers_as_one_by_one(
    benchmarks, constrained, tokenizer, caller
):
    from tinycall.decode import Runner, decode
    from tinycall.grammar import PYTHON

    many, run, _ = benchmarks
    model = caller._run.model
    requests = [row.request for row in tiny.make_rows()] + ["lights off in the hall and play Blur"]
    prompt = run.make_prompt(tokenizer, tiny.FUNCTIONS, PYTHON)
    arm = run.make_arm(tokenizer, tiny.FUNCTIONS, PYTHON, constrained)
    batch = many.Batch(model, prompt.before, rows=7)
    together = many.answer_all(batch, [arm(request) for request in requests])
    runner = Runner(model)
    alone = [decode(runner, arm(request)) for request in requests]
    assert [answer["calls"] for answer in together] == [answer["calls"] for answer in alone]
    assert len({answer["calls"] for answer in together}) > 5


def test_the_tables_say_what_the_saved_answers_say(benchmarks, monkeypatch, capsys):
    _, _, tables = benchmarks
    monkeypatch.setattr(sys, "argv", ["tables.py", "--check"])
    assert tables.main() == 0, capsys.readouterr().out
