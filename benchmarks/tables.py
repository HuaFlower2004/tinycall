"""Turn the saved answers into the tables and the chart of the READMEs.

    python benchmarks/tables.py            rewrite the tables between the markers in the READMEs
    python benchmarks/tables.py --check    only say whether they are up to date (a test does this)
    python benchmarks/tables.py --chart    also draw docs/assets/curve-*.svg (needs matplotlib)

No number in those tables is typed by hand.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from functools import cache
from pathlib import Path

from run import RESULTS, SETS, TODAY, read_set

from tinycall.calls import Call, read, write
from tinycall.data import Row
from tinycall.evaluate import Rate, Report, score

ROOT = Path(__file__).parent.parent
SIZES = ["50", "200", "800", "all"]
TESTS = ["people", "author", "generated"]

# What is compared: the files with the answers, and which of the answers in them.
ARMS = {
    "base": ("{set}-base-free.json", "free"),
    "base_grammar": ("{set}-base-grammar.json", "grammar"),
    "free": ("{set}-all-seed*.json", "free"),
    "tinycall": ("{set}-all-seed*.json", "grammar"),
    "haiku": ("{set}-haiku.json", "prompt"),
}

ENGLISH = {
    "base": "Qwen3-0.6B, functions in the prompt",
    "base_grammar": "the same, only valid calls allowed",
    "free": "trained on your functions",
    "tinycall": "**tinycall**: trained, only valid calls allowed",
    "haiku": "Claude Haiku, functions in the prompt",
    "people": "real people",
    "author": "written one by one",
    "generated": "written by another prompt",
    "to": " to ",
    "sentences": "training sentences",
    "requests": "requests",
    "tokens": "tokens per request",
    "none": "not measured",
}
CHINESE = {
    "base": "Qwen3-0.6B，提示词里带函数说明",
    "base_grammar": "同上，只允许输出合法调用",
    "free": "用你的函数训练过",
    "tinycall": "**tinycall**：训练过，且只允许合法调用",
    "haiku": "Claude Haiku，提示词里带函数说明",
    "people": "真人说的话",
    "author": "逐条手写",
    "generated": "换一套提示词生成",
    "to": "–",
    "sentences": "训练句数",
    "requests": "条请求",
    "tokens": "每条请求的 token 数",
    "none": "未测",
}


# From answers to numbers


@cache
def tests_of(name: str) -> tuple[list, dict[str, list[Row]]]:
    functions, _, tests = read_set(name)
    return functions, tests


@cache
def answers(name: str, test: str, pattern: str, key: str) -> list[list[dict]]:
    """What was answered to the requests of a test, once for every file, which means every seed."""
    files = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(RESULTS.glob(pattern.format(set=name)))
    ]
    return [file[key][test] for file in files if test in file.get(key, {})]


@cache
def reports(name: str, test: str, pattern: str, key: str) -> list[Report]:
    functions, tests = tests_of(name)
    return [
        score(tests[test], [read_answer(answer["calls"]) for answer in run], functions, TODAY)
        for run in answers(name, test, pattern, key)
    ]


def read_answer(text: str | None) -> list[Call] | None:
    """Without a grammar a model may also call cherry-pick, which is not even a name in Python."""
    try:
        return None if text is None else read(text)
    except ValueError:
        return None


def mean(rates: Sequence[Rate]) -> Rate:
    """Several runs over the same requests. More runs do not make the interval smaller."""
    return Rate(statistics.mean(rate.hits for rate in rates), rates[0].total)


def pooled(names: Sequence[str], test: str, arm: str, what: str = "exact") -> Rate | None:
    """The rate over the requests of several sets of functions."""
    total = Rate()
    for name in names:
        found = reports(name, test, *ARMS[arm])
        if not found:
            return None
        rate = mean([getattr(report, what) for report in found])
        total.hits, total.total = total.hits + rate.hits, total.total + rate.total
    return total


def percent(rate: Rate | None, words: dict[str, str], interval: bool = True) -> str:
    if rate is None:
        return words["none"]
    low, high = rate.interval
    more = f" ({low * 100:.0f}{words['to']}{high * 100:.0f})" if interval else ""
    return f"{rate.share * 100:.0f}%{more}"


# The tables


def table(head: Sequence[str], rows: Sequence[Sequence[str]], numbers: bool = True) -> str:
    align = ["---", *["---:" if numbers else "---"] * (len(head) - 1)]
    return "\n".join("| " + " | ".join(row) + " |" for row in [head, align, *rows])


def arms(words: dict[str, str]) -> str:
    """The table of the README: every way to do it, on every kind of request."""
    columns = [("people", ["home"]), ("author", SETS), ("generated", SETS)]
    head = [""]
    for test, names in columns:
        count = sum(len(tests_of(name)[1][test]) for name in names)
        head.append(f"{words[test]}<br>({count} {words['requests']})")
    rows = []
    for arm in ARMS:
        cells = [percent(pooled(names, test, arm), words) for test, names in columns]
        rows.append([words[arm], *cells, tokens(arm) or words["none"]])
    return table([*head, words["tokens"]], rows)


def tokens(arm: str) -> str | None:
    """How many tokens the model reads and writes for a request that was written one by one."""
    counts = [
        answer["tokens"]
        for name in SETS
        for run in answers(name, "author", *ARMS[arm])
        for answer in run
        if "tokens" in answer
    ]
    return f"{statistics.mean(counts):,.0f}" if counts else None


def sets(words: dict[str, str], what: str = "exact") -> str:
    """The same for every set of functions on its own."""
    head = ["", "requests", "untrained", "untrained, grammar", "trained", "tinycall", "Haiku"]
    rows = []
    for name, test in every_test():
        rates = [pooled([name], test, arm, what) for arm in ARMS]
        count = max((rate.total for rate in rates if rate), default=0)
        cells = [percent(rate, words) for rate in rates]
        rows.append([f"{name}, {words[test]}", str(count), *cells])
    return table(head, rows)


def every_test() -> list[tuple[str, str]]:
    return [(name, test) for name in SETS for test in TESTS if test in tests_of(name)[1]]


def curve(words: dict[str, str]) -> str:
    """Exact answers by the number of training sentences."""
    rows = []
    for name, test in every_test():
        rates = [[report.exact for report in runs(name, test, size)] for size in SIZES]
        cells = [percent(mean(found) if found else None, words) for found in rates]
        rows.append([f"{name}, {words[test]}", *cells])
    return table([words["sentences"], *SIZES], rows)


def runs(name: str, test: str, size: str) -> list[Report]:
    return reports(name, test, f"{{set}}-{size}-seed*.json", "grammar")


def templates(words: dict[str, str]) -> str:
    rows = []
    for name, test in every_test():
        cells = []
        for size in ("templates", "all"):
            found = [report.exact for report in runs(name, test, size)]
            cells.append(percent(mean(found) if found else None, words))
        rows.append([f"{name}, {words[test]}", *cells])
    return table(["", "templates", "Claude Haiku as teacher"], rows)


@cache
def judged(test: str) -> list[tuple[float, bool]]:
    """The confidence of every answer of tinycall, and whether the answer was right."""
    found = []
    for name in SETS:
        asked, arm = tests_of(name)[1].get(test), ARMS["tinycall"]
        both = zip(answers(name, test, *arm), reports(name, test, *arm), strict=True)
        for run, report in both:
            wrong = {id(row) for _, row, _ in report.failures}
            for row, answer in zip(asked, run, strict=True):
                found.append((answer["confidence"], id(row) not in wrong))
    return found


def trusted(test: str, limit: float) -> tuple[str, str]:
    """How many requests are answered at this limit, and how many of these answers are right."""
    kept = [right for sure, right in judged(test) if sure >= limit]
    if not kept:
        return ENGLISH["none"], ENGLISH["none"]
    return f"{len(kept) / len(judged(test)):.0%}", f"{statistics.mean(kept):.0%}"


def confidence(words: dict[str, str]) -> str:
    limits = [0, 0.5, 0.8, 0.9, 0.95, 0.99]
    rows = [
        [words[test], *("{}, {} right".format(*trusted(test, limit)) for limit in limits)]
        for test in TESTS
    ]
    return table(["confidence at least", *(f"{limit:g}" for limit in limits)], rows)


def training(words: dict[str, str]) -> str:
    rows = []
    for name in SETS:
        for size in SIZES:
            infos = [
                json.loads(path.read_text(encoding="utf-8"))["training"]
                for path in sorted(RESULTS.glob(f"{name}-{size}-seed*.json"))
            ]
            if infos:
                seconds = [f"{info['seconds']:.0f}" for info in infos]
                memory = max(info["peak_memory_mb"] for info in infos) / 1024
                sentences, epochs = str(infos[0]["sentences"]), str(infos[0]["epochs"])
                rows.append([name, sentences, epochs, ", ".join(seconds), f"{memory:.1f} GB"])
    return table(["set", words["sentences"], "epochs", "seconds", "memory"], rows)


def mistakes(words: dict[str, str]) -> str:
    """What goes wrong, by kind, with the shortest request of each kind as an example."""
    found: dict[str, list[tuple[str, Row, list | None]]] = {}
    totals: Counter[str] = Counter()
    for test in TESTS:
        for name in SETS:
            for report in reports(name, test, "{set}-all-seed0.json", "grammar"):
                totals[test] += report.exact.total
                for kind, row, answer in report.failures:
                    found.setdefault(kind, []).append((test, row, answer))
    rows = []
    for kind, failures in sorted(found.items(), key=lambda item: -len(item[1])):
        counts = Counter(test for test, _, _ in failures)
        # An English one if there is one, because most readers know English.
        order = [(not row.request.isascii(), len(row.request)) for _, row, _ in failures]
        _, row, answer = failures[order.index(min(order))]
        example = f'{kind}<br>"{cell(row.request)}" gave {code(answer)}'
        rows.append([example, *(str(counts[test]) for test in TESTS)])
    return table(["", *(f"{words[test]} ({totals[test]})" for test in TESTS)], rows)


def speed(words: dict[str, str]) -> str:
    rows = []
    for path in sorted(RESULTS.glob("speed-*.json"), reverse=True):
        data = json.loads(path.read_text(encoding="utf-8"))
        for key, found in data.items():
            if isinstance(found, dict):
                rows.append(
                    [
                        f"{path.stem.rsplit('-', 1)[1]}, {key}",
                        f"{found['median_ms']:.0f}",
                        f"{found['p90_ms']:.0f}",
                        f"{found['passes']:.1f}",
                        f"{found['tokens']:.0f}",
                    ]
                )
    return table(["", "median ms", "90% within ms", "model runs", "tokens"], rows)


def failures() -> str:
    """Every request that the first run gets wrong, for people who want to judge themselves."""
    lines = [
        "# Everything the trained models get wrong",
        "",
        "The answers of the first run (seed 0) of the models that were trained on all sentences.",
        "Written by `python benchmarks/tables.py`.",
    ]
    for name in SETS:
        for test in TESTS:
            for report in reports(name, test, "{set}-all-seed0.json", "grammar"):
                wrong, total = len(report.failures), report.exact.total
                lines += ["", f"## {name}, {ENGLISH[test]}: {wrong} of {total}", ""]
                rows = [
                    [cell(row.request), code(answer), code(row.calls), kind]
                    for kind, row, answer in report.failures
                ]
                head = ["request", "answer", "right would be", "mistake"]
                lines.append(table(head, rows, numbers=False))
    return "\n".join(lines) + "\n"


def cell(text: str) -> str:
    return " ".join(text.replace("|", "\\|").split())


def code(calls: list | None) -> str:
    return "?" if calls is None else f"`{cell(write(calls))}`"


TABLES: dict[str, Callable[[], str]] = {
    "arms": lambda: arms(ENGLISH),
    "arms zh": lambda: arms(CHINESE),
    "sets": lambda: sets(ENGLISH),
    "names": lambda: sets(ENGLISH, "names"),
    "false calls": lambda: sets(ENGLISH, "false_calls"),
    "curve": lambda: curve(ENGLISH),
    "templates": lambda: templates(ENGLISH),
    "confidence": lambda: confidence(ENGLISH),
    "training": lambda: training(ENGLISH),
    "mistakes": lambda: mistakes(ENGLISH),
    "speed": lambda: speed(ENGLISH),
}


def number(what: str, which: str) -> str:
    """A number inside a sentence. `73%<!-- people tinycall -->` says where the 73% is from."""
    if what in TESTS:
        names = [name for name in SETS if what in tests_of(name)[1]]
        return percent(pooled(names, what, which), ENGLISH, interval=False)
    if what == "false":
        found = [pooled([name], test, which, "false_calls") for name, test in every_test()]
        rates = [rate for rate in found if rate]
        total = Rate(sum(rate.hits for rate in rates), sum(rate.total for rate in rates))
        return percent(total, ENGLISH, interval=False)
    if what in ("answered", "trusted"):  # with --min-confidence 0.9
        return trusted(which, 0.9)[what == "trusted"]
    if what == "tokens":
        return tokens(which) or ENGLISH["none"]
    if what in ("cuda", "cpu"):  # the median time for one request in milliseconds
        found = json.loads((RESULTS / f"speed-home-{what}.json").read_text(encoding="utf-8"))
        cold, warm = (
            found["untrained, grammar" + more]["median_ms"] for more in (", nothing cached", "")
        )
        value = cold - warm if which == "descriptions" else found["trained, grammar"]["median_ms"]
        return f"{value:,.0f}"
    if what == "training":
        infos = [
            json.loads(path.read_text(encoding="utf-8"))["training"]
            for path in RESULTS.glob("*-all-seed*.json")
        ]
        if which == "minutes":
            return f"{statistics.mean(info['seconds'] for info in infos) / 60:.0f}"
        return f"{max(info['peak_memory_mb'] for info in infos) / 1024:.1f}"
    raise ValueError(f"no number is called {what} {which}")


def filled(text: str) -> str:
    """A document with all of its tables and numbers written anew."""

    def fill_table(match: re.Match[str]) -> str:
        return f"<!-- table: {match[1]} -->\n{TABLES[match[1]]()}\n<!-- end -->"

    def fill_number(match: re.Match[str]) -> str:
        return f"{number(match[1], match[2])}<!-- {match[1]} {match[2]} -->"

    text = re.sub(r"<!-- table: ([\w ]+) -->\n.*?<!-- end -->", fill_table, text, flags=re.DOTALL)
    return re.sub(r"[\d.,]+%?<!-- (\w+) (\w+) -->", fill_number, text)


def documents() -> dict[Path, str]:
    """Every file that this script writes, as it should be."""
    files = [ROOT / "README.md", ROOT / "README.zh-CN.md", ROOT / "benchmarks" / "README.md"]
    wanted = {path: filled(path.read_text(encoding="utf-8")) for path in files if path.exists()}
    return wanted | {ROOT / "benchmarks" / "FAILURES.md": failures()}


# The chart. Colors and sizes are chosen so that color-blind readers can tell the lines apart.

LOOKS = {
    "light": {
        "surface": "#ffffff",
        "ink": "#191919",
        "soft": "#666666",
        "grid": "#e7e7e7",
        "axis": "#c2c2c2",
        "generated": "#257de0",
        "author": "#f47230",
        "people": "#00b894",
    },
    "dark": {
        "surface": "#191919",
        "ink": "#efefef",
        "soft": "#9c9c9c",
        "grid": "#303030",
        "axis": "#474747",
        "generated": "#338ced",
        "author": "#e76624",
        "people": "#00a888",
    },
}


def draw(look: dict[str, str], path: Path) -> None:
    import matplotlib

    matplotlib.use("svg")
    from matplotlib import pyplot

    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # not all fonts exist
    fonts = ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"]
    pyplot.rcParams.update({"font.family": fonts, "font.size": 10, "svg.hashsalt": "tinycall"})
    figure, panels = pyplot.subplots(1, 3, figsize=(9.2, 3.3), sharey=True)
    figure.patch.set_facecolor(look["surface"])
    handles = {}
    for panel, name in zip(panels, SETS, strict=True):
        functions, tests = tests_of(name)
        labelled: list[float] = []
        for test in [test for test in TESTS if test in tests]:
            x, low, middle, high = [], [], [], []
            for size in SIZES:
                shares = [report.exact.share * 100 for report in runs(name, test, size)]
                if shares:
                    x.append(size_of(name, size))
                    low.append(min(shares))
                    high.append(max(shares))
                    middle.append(statistics.mean(shares))
            panel.fill_between(x, low, high, color=look[test], alpha=0.12, linewidth=0)
            (handles[test],) = panel.plot(
                x,
                middle,
                color=look[test],
                linewidth=2,
                marker="o",
                markersize=7.5,
                markeredgecolor=look["surface"],
                markeredgewidth=1.5,
                solid_capstyle="round",
                clip_on=False,
            )
            # Two labels on top of each other are worse than one; the table has all numbers.
            if middle and all(abs(middle[-1] - other) > 7 for other in labelled):
                labelled.append(middle[-1])
                panel.annotate(
                    f"{middle[-1]:.0f}%",
                    (x[-1], middle[-1]),
                    xytext=(8, 0),
                    textcoords="offset points",
                    va="center",
                    color=look["ink"],
                )
        panel.set_title(f"{name}, {len(functions)} functions", loc="left", color=look["ink"])
        panel.set_xscale("log")
        ticks = [size_of(name, size) for size in SIZES]
        panel.set_xticks(ticks, [f"{size:,}" for size in ticks])
        panel.minorticks_off()
        panel.set_xlim(42, 3200)
        panel.set_ylim(0, 100)
        panel.set_yticks(range(0, 101, 25), [f"{share}%" for share in range(0, 101, 25)])
        panel.set_facecolor(look["surface"])
        panel.grid(axis="y", color=look["grid"], linewidth=0.8)
        panel.set_axisbelow(True)
        panel.tick_params(length=0, labelcolor=look["soft"])
        for side in ("top", "left", "right"):
            panel.spines[side].set_visible(False)
        panel.spines["bottom"].set_color(look["axis"])
    panels[1].set_xlabel("training sentences", color=look["soft"])
    panels[0].set_ylabel("requests answered exactly right", color=look["soft"])
    figure.legend(
        [handles[test] for test in handles],
        [ENGLISH[test] for test in handles],
        loc="upper left",
        bbox_to_anchor=(0.045, 1.0),
        ncols=3,
        frameon=False,
        labelcolor=look["ink"],
        handlelength=1.6,
        columnspacing=1.8,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, facecolor=look["surface"], metadata={"Date": None})
    pyplot.close(figure)


def size_of(name: str, size: str) -> int:
    path = next(iter(sorted(RESULTS.glob(f"{name}-{size}-seed*.json"))))
    return json.loads(path.read_text(encoding="utf-8"))["size"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--chart", action="store_true")
    args = parser.parse_args()
    old = [
        path.name
        for path, text in documents().items()
        if not path.exists() or path.read_text(encoding="utf-8") != text
    ]
    if args.check:
        print("\n".join(f"{name} is not up to date" for name in old) or "all tables are up to date")
        return 1 if old else 0
    for path, text in documents().items():
        path.write_text(text, encoding="utf-8", newline="\n")
    print("changed:", ", ".join(old) or "nothing")
    if args.chart:
        for name, look in LOOKS.items():
            draw(look, ROOT / "docs" / "assets" / f"curve-{name}.svg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
