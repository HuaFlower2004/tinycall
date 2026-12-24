"""The ``tinycall`` command."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tinycall import __version__

if TYPE_CHECKING:
    from tinycall.caller import Answer, Caller, Fallback
    from tinycall.schema import Function

BASE = "Qwen/Qwen3-0.6B"
TEACHERS = "openai/<model>, claude-cli/<model>, hf/<model>, templates, or a model with --base-url"


class Paths:
    """Everything that belongs to app.py lies next to it."""

    def __init__(self, functions: str) -> None:
        self.functions = Path(functions)
        self.data = self.functions.with_suffix(".data.jsonl")
        self.answers = self.functions.with_suffix(".teacher.sqlite")
        self.model = self.functions.with_suffix(".tinycall")


# The commands


def example(args: argparse.Namespace) -> None:
    from tinycall.example import copy_example

    for path in copy_example(Path.cwd(), args.force):
        say(f"wrote {path.name}")
    say("next: tinycall train home.py")


def data(args: argparse.Namespace) -> None:
    from tinycall.data import save, write_rows
    from tinycall.schema import load_functions
    from tinycall.teachers import Desk, open_teacher

    paths = Paths(args.functions)
    functions = load_functions(paths.functions)
    output = args.output or paths.data
    if output.exists() and not args.force:
        raise ValueError(f"{output} exists; add --force to replace it")
    if args.count < 1:
        raise ValueError("--count has to be at least 1")
    languages = [name.strip() for name in args.languages.split(",") if name.strip()]
    plural = "s" if len(functions) > 1 else ""
    say(f"{len(functions)} function{plural}, {args.count} sentences by {args.teacher}")
    if args.teacher == "templates":
        from tinycall.templates import write_from_templates

        rows = write_from_templates(functions, args.count, args.seed)
    else:
        bar = Progress()
        desk = Desk(open_teacher(args.teacher, args.base_url), paths.answers, args.budget, bar)
        rows = write_rows(functions, desk, args.count, languages or ["English"], args.seed)
        bar.done()
    save(rows, output)
    splits = Counter(row.split for row in rows)
    say(f"{output}: {splits['train']} sentences for training, {splits['test']} held out")


def train(args: argparse.Namespace) -> None:
    from tinycall.data import load
    from tinycall.schema import load_functions

    paths = Paths(args.functions)
    functions = load_functions(paths.functions)
    source = args.data or paths.data
    if not source.exists() and args.data is None:
        raise ValueError(f"there is no {source}; write it with: tinycall data {paths.functions}")
    rows = load(source, functions)
    training = [row for row in rows if row.split == "train"][: args.examples]
    held_out = [row for row in rows if row.split == "test"]

    from tinycall.train import Settings
    from tinycall.train import train as run

    quiet()
    settings = Settings(
        model=args.model, epochs=args.epochs, seed=args.seed, learning_rate=args.learning_rate
    )
    folder = args.output or paths.model
    info = run(functions, training, folder, settings, paths.functions, args.device, report=say)
    say(f"{folder} is ready after {info['training']['seconds']:.0f} s")
    if held_out:
        from tinycall.caller import load as load_model
        from tinycall.evaluate import score

        caller = load_model(folder, functions, args.device)
        report = score(held_out, [caller(row.request) for row in held_out], functions)
        say(f"held-out requests answered exactly right: {report.exact}")


def evaluate(args: argparse.Namespace) -> None:
    from tinycall.caller import load as load_model
    from tinycall.data import load
    from tinycall.evaluate import score, show
    from tinycall.schema import load_functions

    paths = Paths(args.functions)
    functions = load_functions(paths.functions)
    rows = load(args.data or paths.data, functions)
    if not args.data:
        rows = [row for row in rows if row.split == "test"]
    if not rows:
        raise ValueError("there is nothing to test: no line has the split test")
    quiet()
    caller = load_model(args.model or paths.model, functions, args.device)
    bar = Progress()
    answers = []
    for number, row in enumerate(rows, 1):
        answers.append(caller(row.request))
        bar(f"{number} of {len(rows)}")
    bar.done()
    print(show(score(rows, answers, functions), args.examples))


def run(args: argparse.Namespace) -> None:
    from tinycall.caller import load as load_model
    from tinycall.schema import load_functions

    paths = Paths(args.functions)
    functions = load_functions(paths.functions)
    folder = args.model or paths.model
    if not folder.exists():
        raise ValueError(f"there is no {folder}; make it with: tinycall train {paths.functions}")
    fallback = make_fallback(args.fallback, args.base_url, functions)
    quiet()
    started = time.perf_counter()
    caller = load_model(folder, functions, args.device, args.min_confidence, fallback)
    if args.request:
        show_answer(caller, " ".join(args.request), args)
        return
    terminal = sys.stdin.isatty()
    if terminal:
        say(f"ready after {time.perf_counter() - started:.1f} s; an empty line ends the session")
    while True:
        if terminal:
            print("> ", end="", file=sys.stderr, flush=True)
        line = sys.stdin.readline()
        if not line or (terminal and not line.strip()):
            return
        if line.strip():
            show_answer(caller, line, args)


def serve(args: argparse.Namespace) -> None:
    from tinycall.caller import load as load_model
    from tinycall.schema import load_functions
    from tinycall.server import make_server

    paths = Paths(args.functions)
    functions = load_functions(paths.functions)
    fallback = make_fallback(args.fallback, args.base_url, functions)
    folder = args.model or paths.model
    quiet()
    caller = load_model(folder, functions, args.device, args.min_confidence, fallback)
    server = make_server(caller, paths.functions.stem, args.host, args.port)
    say(f"serving {len(functions)} functions at http://{args.host}:{server.server_port}/v1")
    try:
        server.serve_forever()
    finally:
        server.server_close()


def export(args: argparse.Namespace) -> None:
    from tinycall.export import export as run

    paths = Paths(args.functions)
    output = args.output or paths.functions.with_suffix(".merged")
    if output.exists() and any(output.iterdir()) and not args.force:
        raise ValueError(f"{output} is not empty; add --force to write into it")
    quiet()
    run(args.model or paths.model, output)
    say(f"{output} holds an ordinary model with the adapter merged into it")


# Helpers


def quiet() -> None:
    """Loading a model from disk needs no progress bar. Downloading one does."""
    from huggingface_hub.utils import enable_progress_bars
    from transformers.utils import logging

    logging.disable_progress_bar()
    logging.set_verbosity_error()
    enable_progress_bars()


def make_fallback(
    teacher: str | None, base_url: str | None, functions: Sequence[Function]
) -> Fallback | None:
    """Ask a bigger model whenever the small one is not sure."""
    if teacher is None:
        return None
    from tinycall.data import ask_for_calls
    from tinycall.teachers import Desk, open_teacher

    desk = Desk(open_teacher(teacher, base_url))
    return lambda request: ask_for_calls(functions, desk, [request])[0]


def show_answer(caller: Caller, request: str, args: argparse.Namespace) -> None:
    try:
        answer = caller(request)
    except ValueError as error:
        say(f"tinycall: {error}")
        return
    if args.json:
        print(json.dumps(as_json(answer), ensure_ascii=False), flush=True)
        return
    ink = Ink(sys.stdout)
    side = [f"{answer.confidence:.0%}", f"{answer.milliseconds:.0f} ms"]
    side += [f"needs {name}" for call in answer for name in call.missing]
    side += [] if answer.sure else ["not sure"]
    print(f"{ink.call(str(answer))}  {ink.dim('  '.join(side))}", flush=True)
    if args.execute and answer.sure:
        for call in answer:
            if not call.missing:
                result = call()
                if result is not None:
                    print(result, flush=True)


def as_json(answer: Answer) -> dict[str, Any]:
    calls = [{"name": c.name, "arguments": c.arguments, "missing": c.missing} for c in answer]
    return {
        "calls": calls,
        "confidence": round(answer.confidence, 4),
        "sure": answer.sure,
        "milliseconds": round(answer.milliseconds, 1),
    }


class Ink:
    """Colors for a terminal, and none for a file."""

    def __init__(self, stream: Any) -> None:
        wanted = stream.isatty() or os.environ.get("FORCE_COLOR")
        self.on = bool(wanted) and "NO_COLOR" not in os.environ

    def call(self, text: str) -> str:
        return f"\x1b[1;36m{text}\x1b[0m" if self.on else text

    def dim(self, text: str) -> str:
        return f"\x1b[2m{text}\x1b[0m" if self.on else text


def say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


class Progress:
    """One line that keeps changing in a terminal, and nothing in a log file."""

    def __init__(self) -> None:
        self.on = sys.stderr.isatty()

    def __call__(self, text: str) -> None:
        if self.on:
            print(f"\r\x1b[K{text}", end="", file=sys.stderr, flush=True)

    def done(self) -> None:
        self("")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tinycall",
        description="Write Python functions. Get a small local model that calls them.",
    )
    parser.add_argument("--version", action="version", version=f"tinycall {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    def command(name: str, start: Callable[[argparse.Namespace], None], help: str) -> Any:
        sub = commands.add_parser(name, help=help, description=help)
        sub.set_defaults(start=start)
        if name != "example":
            sub.add_argument("functions", help="your .py file, or a .json file with OpenAI tools")
        return sub

    def model_options(sub: Any) -> None:
        sub.add_argument("--model", type=Path, help="trained folder (app.tinycall next to app.py)")
        sub.add_argument("--device", help="cuda or cpu (cuda if there is one)")

    def doubt_options(sub: Any) -> None:
        sub.add_argument(
            "--min-confidence", type=float, default=0.0, metavar="P", help="below this, be not sure"
        )
        sub.add_argument("--fallback", metavar="TEACHER", help="whom to ask then, instead of you")
        sub.add_argument("--base-url", help="address of the fallback, if it is your own server")

    sub = command("example", example, "write home.py and its training sentences to this folder")
    sub.add_argument("--force", action="store_true", help="replace existing files")

    sub = command("data", data, "let a bigger model write training sentences")
    sub.add_argument("--teacher", required=True, help=TEACHERS)
    sub.add_argument("--base-url", help="address of any other OpenAI-compatible server")
    sub.add_argument("--count", type=int, default=1000, help="sentences to keep (%(default)s)")
    sub.add_argument("--languages", default="English", help="for example English,Chinese")
    sub.add_argument("--budget", type=int, default=1000, help="most questions to the teacher")
    sub.add_argument("--seed", type=int, default=0)
    sub.add_argument("--output", type=Path, help="default: app.data.jsonl next to app.py")
    sub.add_argument("--force", action="store_true", help="replace an existing file")

    sub = command("train", train, "fine-tune a small model on the sentences")
    sub.add_argument("--data", type=Path, help="default: app.data.jsonl next to app.py")
    sub.add_argument("--model", default=BASE, help="base model from Hugging Face (%(default)s)")
    sub.add_argument("--epochs", type=int, help="default: 8, or more if there are few sentences")
    sub.add_argument("--learning-rate", type=float, default=1e-3)
    sub.add_argument("--examples", type=int, help="use only the first N training sentences")
    sub.add_argument("--seed", type=int, default=0)
    sub.add_argument("--device", help="cuda or cpu (cuda if there is one)")
    sub.add_argument("--output", type=Path, help="default: app.tinycall next to app.py")

    sub = command("eval", evaluate, "count what the model gets right on sentences it has not seen")
    sub.add_argument("--data", type=Path, help="your own test file instead of the held-out part")
    sub.add_argument("--examples", type=int, default=3, help="failures to show of each kind")
    model_options(sub)

    sub = command("run", run, "turn a request into a call")
    sub.add_argument("request", nargs="*", help="without one, requests are read line by line")
    sub.add_argument("--execute", action="store_true", help="also run your function")
    sub.add_argument("--json", action="store_true", help="one JSON object per request")
    model_options(sub)
    doubt_options(sub)

    sub = command("serve", serve, "answer /v1/chat/completions like OpenAI does")
    sub.add_argument("--host", default="127.0.0.1")
    sub.add_argument("--port", type=int, default=8000)
    model_options(sub)
    doubt_options(sub)

    sub = command("export", export, "merge the adapter and save an ordinary model")
    sub.add_argument("--output", type=Path, help="default: app.merged next to app.py")
    sub.add_argument("--force", action="store_true", help="write into a folder with content")
    sub.add_argument("--model", type=Path, help="trained folder (app.tinycall next to app.py)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):  # a Windows console may not know every character
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    from tinycall.teachers import TeacherError

    try:
        args.start(args)
    except KeyboardInterrupt:
        say("\nstopped")
        return 130
    except BrokenPipeError:
        # Somebody like `head` has read enough. Python would complain again when it flushes.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    except (ValueError, OSError, TeacherError) as error:
        say(f"tinycall: {error}")
        return 1
    except RuntimeError as error:
        if type(error).__name__ != "OutOfMemoryError":  # torch may not even be loaded
            raise
        say(
            "tinycall: the GPU has not enough free memory. "
            "Close other programs that use it, or add --device cpu"
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
