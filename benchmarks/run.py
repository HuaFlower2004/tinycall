"""Run the experiments behind the README and save every answer in benchmarks/results.

    python benchmarks/run.py curve            train on 50, 200, 800 and all sentences, and on
                                              sentences from templates; test each model (GPU)
    python benchmarks/run.py base             the model without training, tools in the prompt (GPU)
    python benchmarks/run.py teacher          Claude Haiku with the same functions (Claude Code)

What is finished is skipped, so each command can be stopped and started again. `tables.py` turns the
saved answers into the numbers and pictures of the README.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from collections.abc import Callable, Generator
from datetime import date
from pathlib import Path

import torch
from many import Batch, answer_all

from tinycall.calls import write
from tinycall.data import Row, ask_for_calls, load, without_twins
from tinycall.decode import choose, choose_freely
from tinycall.grammar import HERMES, PYTHON, Grammar, Syntax
from tinycall.model import BASE, Prompt, load_base, load_lora, pick_device
from tinycall.schema import Function, load_functions
from tinycall.teachers import Desk, open_teacher
from tinycall.templates import write_from_templates
from tinycall.train import Settings, train

HERE = Path(__file__).parent
RESULTS = HERE / "results"
WORK = HERE / "work"  # adapters; not in git
SETS = ["home", "git", "support"]
TODAY = date(2026, 12, 24)  # the day on which the test requests were written

SYSTEM = (
    "You control an app through functions. Call the functions that the user asks for, several if "
    "needed. If none of them can do what the user wants, answer with one short sentence instead. "
    "If the user leaves out a required argument, pass null for it. "
    f"Today is {TODAY:%A}, {TODAY}."
)

Arm = Callable[[str], Generator]  # from a request to the questions for the model; see decode.py


def read_set(name: str) -> tuple[list[Function], list[Row], dict[str, list[Row]]]:
    """The functions, the training sentences, and the tests by name."""
    functions = load_functions(HERE.parent / "examples" / f"{name}.py")
    rows = without_twins(load(HERE.parent / "examples" / f"{name}.data.jsonl", functions))
    tests = {"held_out": [row for row in rows if row.split == "test"]}
    for path in sorted((HERE / "tests").glob(f"{name}.*.jsonl")):
        tests[path.name.split(".")[1]] = load(path, functions)
    return functions, [row for row in rows if row.split == "train"], tests


def make_prompt(tokenizer, functions: list[Function], syntax: Syntax) -> Prompt:
    """The trained model sees only the request. The untrained one needs to be told everything."""
    if syntax is PYTHON:
        return Prompt(tokenizer)
    return Prompt(tokenizer, SYSTEM, [function.to_json() for function in functions])


def make_arm(tokenizer, functions, syntax: Syntax, constrained: bool, jump: bool = True) -> Arm:
    prompt = make_prompt(tokenizer, functions, syntax)
    grammar = Grammar(functions, tokenizer, syntax)
    untrained = syntax is HERMES
    first_token = grammar.tokens("<tool_call>")

    def free(request: str) -> Generator:
        written, count = yield from choose_freely(prompt(request), grammar.end)
        text = tokenizer.decode(written)
        try:
            calls = write(syntax.read(text))
        except ValueError:
            calls = None
        return {"calls": calls, "text": text, "tokens": count, "passes": len(written) + 1}

    def arm(request: str) -> Generator:
        tokens = prompt(request)
        if untrained and (int((yield tokens).argmax()),) != first_token:
            # An untrained model declines in words, so it decides on its own whether to call.
            return {"calls": "no_call", "tokens": len(tokens), "passes": 1}
        state = grammar.start(request, must_call=untrained)
        answer = yield from choose(tokens, state, jump)
        found = {"calls": write(answer.calls), "confidence": round(answer.confidence, 4)}
        return found | {"tokens": answer.tokens, "passes": answer.passes + untrained}

    return arm if constrained else free


def measure(model, prompt: Prompt, arm: Arm, tests: dict[str, list[Row]]) -> dict[str, list]:
    batch = Batch(model, prompt.before, rows=16 if len(prompt.before) > 100 else 32)
    return {
        name: answer_all(batch, [arm(row.request) for row in rows]) for name, rows in tests.items()
    }


def save(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}" for k, v in content.items()]
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8", newline="\n")


def free_memory() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def curve(names: list[str], seeds: list[int], sizes: list[str], until: float) -> None:
    for seed in seeds:
        for name in names:
            functions, rows, tests = read_set(name)
            for size in sizes:
                key = f"{name}-{size}-seed{seed}"
                path, folder = RESULTS / f"{key}.json", WORK / key
                if path.exists():
                    continue
                if time.time() > until:
                    print("out of time, start again to go on")
                    return
                training = rows if size == "all" else rows[: int(size)] if size.isdigit() else []
                if size == "templates":
                    made = write_from_templates(functions, 2000, seed)
                    training = [row for row in made if row.split == "train"]
                settings = Settings(seed=seed)
                info = train(functions, training, folder, settings, report=lambda text: None)
                free_memory()
                model, tokenizer = load_base(BASE, pick_device())
                load_lora(model, folder)
                prompt = make_prompt(tokenizer, functions, PYTHON)
                content = {"set": name, "size": len(training), "seed": seed}
                content["training"] = info["training"]
                arm = make_arm(tokenizer, functions, PYTHON, constrained=True)
                content["grammar"] = measure(model, prompt, arm, tests)
                if size == "all":
                    arm = make_arm(tokenizer, functions, PYTHON, constrained=False)
                    content["free"] = measure(model, prompt, arm, tests)
                else:
                    shutil.rmtree(folder)
                save(path, content)
                del model
                free_memory()
                print(key, f"{info['training']['seconds']:.0f} s of training", flush=True)


def base(names: list[str], until: float) -> None:
    model, tokenizer = load_base(BASE, pick_device())
    for name in names:
        functions, _, tests = read_set(name)
        tests.pop("held_out")
        for constrained in (True, False):
            key = "grammar" if constrained else "free"
            path = RESULTS / f"{name}-base-{key}.json"
            if path.exists() or time.time() > until:
                continue
            prompt = make_prompt(tokenizer, functions, HERMES)
            arm = make_arm(tokenizer, functions, HERMES, constrained)
            save(path, {"set": name, key: measure(model, prompt, arm, tests)})
            free_memory()
            print(path.name, flush=True)


def teacher(names: list[str]) -> None:
    for name in names:
        path = RESULTS / f"{name}-haiku.json"
        if path.exists():
            continue
        functions, _, tests = read_set(name)
        tests.pop("held_out")
        desk = Desk(open_teacher("claude-cli/haiku"), HERE / "tests" / f"{name}.haiku.sqlite")
        answers = {}
        for test, rows in tests.items():
            found = ask_for_calls(functions, desk, [row.request for row in rows], batch=10)
            answers[test] = [{"calls": None if calls is None else write(calls)} for calls in found]
        save(path, {"set": name, "prompt": answers})
        print(path.name, desk.asked, "questions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("what", choices=["curve", "base", "teacher"])
    parser.add_argument("--sets", default=",".join(SETS))
    parser.add_argument("--seeds", default="0", help="for example 0,1,2")
    parser.add_argument("--sizes", default="all,50,200,800,templates")
    parser.add_argument("--minutes", type=float, default=1e6, help="start nothing new after this")
    args = parser.parse_args()
    names, until = args.sets.split(","), time.time() + args.minutes * 60
    if args.what == "curve":
        curve(names, [int(seed) for seed in args.seeds.split(",")], args.sizes.split(","), until)
    elif args.what == "base":
        base(names, until)
    else:
        teacher(names)
