import io
import json
import subprocess
import sys

import pytest
import torch

from tinycall.cli import main


def tinycall(*words):
    return main([str(word) for word in words])


def test_train_says_what_it_does(project, tmp_path, capsys):
    options = ["--model", project / "base", "--device", "cpu", "--epochs", 1, "--examples", 10]
    assert tinycall("train", project / "toy.py", *options, "--output", tmp_path / "out") == 0
    said = capsys.readouterr().err.splitlines()
    assert said[0] == "10 sentences, 1 epoch"
    assert said[1].startswith("epoch 1  loss ")
    assert said[2].startswith(f"{tmp_path / 'out'} is ready after ")
    info = json.loads((tmp_path / "out" / "tinycall.json").read_text(encoding="utf-8"))
    assert info["training"]["sentences"] == 10
    assert info["source"] == "toy.py"


def test_run_prints_the_call(project, capsys):
    assert tinycall("run", project / "toy.py", "hall", "light", "on", "--device", "cpu") == 0
    out = capsys.readouterr().out
    assert out.startswith('set_light(room="hall", on=True)  ')
    assert "\x1b" not in out


def test_run_executes_only_when_told(project, capsys):
    options = ["--device", "cpu"]
    tinycall("run", project / "toy.py", "play Bach", *options)
    assert "playing" not in capsys.readouterr().out
    tinycall("run", project / "toy.py", "play Bach", "--execute", *options)
    assert capsys.readouterr().out.splitlines()[1] == "playing Bach"
    options += ["--execute", "--min-confidence", 1.01]
    tinycall("run", project / "toy.py", "play Bach", *options)
    out = capsys.readouterr().out
    assert "not sure" in out
    assert "playing" not in out


def test_run_reads_lines(project, capsys, monkeypatch):
    lines = ["play Bach", "", "thanks", "x" * 2000, "hall light on"]
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n".join(lines)))
    assert tinycall("run", project / "toy.py", "--json", "--device", "cpu") == 0
    captured = capsys.readouterr()
    answers = [json.loads(line) for line in captured.out.splitlines()]
    assert [answer["calls"] for answer in answers] == [
        [{"name": "play", "arguments": {"music": "Bach"}, "missing": []}],
        [],
        [{"name": "set_light", "arguments": {"room": "hall", "on": True}, "missing": []}],
    ]
    assert "a request can have 1000 characters, not 2000" in captured.err


def test_eval(project, tmp_path, capsys):
    path = tmp_path / "mine.jsonl"
    lines = [("hall light on", "set_light(room='hall', on=True)"), ("play Bach", "no_call")]
    text = "\n".join(json.dumps({"request": r, "calls": c}) for r, c in lines)
    path.write_text(text, encoding="utf-8")
    assert tinycall("eval", project / "toy.py", "--data", path, "--device", "cpu") == 0
    out = capsys.readouterr().out
    assert "exactly right      1/2  50%" in out
    assert "1 x called a function although none fits" in out


def test_export_is_an_ordinary_model(project, caller, capsys):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert tinycall("export", project / "toy.py") == 0
    folder = project / "toy.merged"
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForCausalLM.from_pretrained(folder)
    chat = [{"role": "user", "content": "play Bach"}]
    text = tokenizer.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")
    ours = caller._run.model(input_ids=ids["input_ids"]).logits
    difference = (model(**ids).logits - ours).abs().max()
    assert difference < 0.05 * ours.abs().max()  # it is saved in half precision
    assert [t["function"]["name"] for t in json.loads((folder / "tools.json").read_text())] == [
        "set_light",
        "play",
    ]
    assert tinycall("export", project / "toy.py") == 1
    assert "is not empty; add --force" in capsys.readouterr().err


def test_data_from_templates(tmp_path, capsys):
    path = tmp_path / "app.py"
    path.write_text("def greet(name: str, loud: bool = False): 'Say hello.'", encoding="utf-8")
    assert tinycall("data", path, "--teacher", "templates", "--count", 50) == 0
    assert len((tmp_path / "app.data.jsonl").read_text(encoding="utf-8").splitlines()) == 50
    assert tinycall("data", path, "--teacher", "templates") == 1
    assert "app.data.jsonl exists; add --force" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("words", "message"),
    [
        (["run", "nowhere.py", "hi"], "there is no file nowhere.py"),
        (["train", "{folder}/app.py"], "app.data.jsonl; write it with: tinycall data"),
        (["run", "{folder}/app.py", "hi"], "app.tinycall; make it with: tinycall train"),
        (["serve", "{folder}/app.py"], "app.tinycall is not a folder made by `tinycall train`"),
        (["export", "{folder}/app.py"], "app.tinycall is not a folder made by `tinycall train`"),
        (["eval", "{folder}/app.py"], "there is no file"),
        (["data", "{folder}/app.py", "--teacher", "gpt"], "'gpt' is not a teacher"),
        (["data", "{folder}/app.py", "--teacher", "templates", "--count", "0"], "at least 1"),
    ],
)
def test_mistakes_are_explained_in_one_line(tmp_path, capsys, words, message):
    (tmp_path / "app.py").write_text("def greet(name: str): 'Say hello.'", encoding="utf-8")
    assert tinycall(*(word.format(folder=tmp_path) for word in words)) == 1
    said = capsys.readouterr().err.strip().splitlines()
    assert message in said[-1]
    assert said[-1].startswith("tinycall: ")


def test_ctrl_c_is_not_a_crash(monkeypatch, capsys):
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("tinycall.schema.load_functions", interrupted)
    assert tinycall("eval", "app.py") == 130
    assert capsys.readouterr().err.strip() == "stopped"


def test_a_full_gpu_is_explained(monkeypatch, capsys):
    def too_much(*args, **kwargs):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")

    monkeypatch.setattr("tinycall.schema.load_functions", too_much)
    assert tinycall("train", "app.py") == 1
    said = capsys.readouterr().err.strip().splitlines()
    assert len(said) == 1
    assert "not enough free memory" in said[0]
    assert "--device cpu" in said[0]


def test_help_does_not_load_torch():
    code = "import sys; from tinycall.cli import build_parser; build_parser().format_help(); "
    code += "import tinycall; print('torch' in sys.modules)"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "False"


def test_module_can_be_run():
    command = [sys.executable, "-m", "tinycall", "--version"]
    done = subprocess.run(command, capture_output=True, text=True, check=True)
    assert done.stdout.startswith("tinycall 0.")
