"""The ``tinycall`` command."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

from tinycall import __version__


class Paths:
    """Everything that belongs to app.py lies next to it."""

    def __init__(self, functions: str) -> None:
        self.functions = Path(functions)
        self.data = self.functions.with_suffix(".data.jsonl")
        self.answers = self.functions.with_suffix(".teacher.sqlite")
        self.model = self.functions.with_suffix(".tinycall")


def data(args: argparse.Namespace) -> None:
    from tinycall.data import save, write_rows
    from tinycall.schema import load_functions
    from tinycall.teachers import Desk, open_teacher

    paths = Paths(args.functions)
    functions = load_functions(paths.functions)
    output = args.output or paths.data
    if output.exists() and not args.force:
        raise ValueError(f"{output} exists; add --force to replace it")
    languages = [name.strip() for name in args.languages.split(",") if name.strip()]
    desk = Desk(open_teacher(args.teacher, args.base_url), paths.answers, args.budget)
    say(f"{len(functions)} functions, {args.count} sentences by {args.teacher}")
    show = progress()
    rows = write_rows(
        functions,
        desk,
        args.count,
        languages or ["English"],
        args.seed,
        progress=lambda kept, written: show(
            f"{kept} of {args.count} kept, {written} written, {desk.asked} calls to the teacher"
        ),
    )
    save(rows, output)
    splits = Counter(row.split for row in rows)
    say(f"{output}: {splits['train']} sentences for training, {splits['test']} held out")


def say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def progress() -> Callable[[str], None]:
    """One line that keeps changing in a terminal, and separate lines in a log file."""
    if not sys.stderr.isatty():
        return say

    def show(text: str) -> None:
        print(f"\r\x1b[K{text}", end="", file=sys.stderr, flush=True)

    return show


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tinycall",
        description="Write Python functions. Get a small local model that calls them.",
    )
    parser.add_argument("--version", action="version", version=f"tinycall {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    def command(name: str, run: Callable[[argparse.Namespace], None], help: str):
        sub = commands.add_parser(name, help=help, description=help)
        sub.set_defaults(run=run)
        sub.add_argument("functions", help="your .py file, or a .json file with OpenAI tools")
        return sub

    sub = command("data", data, "let a teacher model write training sentences")
    sub.add_argument("--teacher", required=True, help="for example claude-cli/haiku")
    sub.add_argument("--base-url", help="address of any other OpenAI-compatible server")
    sub.add_argument("--count", type=int, default=1000, help="sentences to keep (%(default)s)")
    sub.add_argument("--languages", default="English", help="for example English,Chinese")
    sub.add_argument("--budget", type=int, default=1000, help="most calls to the teacher")
    sub.add_argument("--seed", type=int, default=0)
    sub.add_argument("--output", type=Path, help="default: app.data.jsonl next to app.py")
    sub.add_argument("--force", action="store_true", help="replace an existing file")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):  # a Windows console may not know every character
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    from tinycall.teachers import TeacherError

    try:
        args.run(args)
    except KeyboardInterrupt:
        say("\nstopped")
        return 130
    except (ValueError, OSError, TeacherError) as error:
        say(f"tinycall: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
