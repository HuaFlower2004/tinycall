"""Fine-tune a small model on requests and their calls. The whole recipe is in this file.

The model sees a request without any description of the functions and learns to write the call. The
descriptions would cost a thousand tokens per request, and after training it does not need them.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional

from tinycall import __version__
from tinycall.calls import Call, write
from tinycall.data import Row, without_twins
from tinycall.grammar import Grammar, follow
from tinycall.model import BASE, Prompt, add_lora, load_base, lora_layers, pick_device, save_lora
from tinycall.schema import Function, ListOf, Text
from tinycall.words import stands_in

IGNORE = -100  # the label of tokens that are not part of the loss
MOST_TOKENS = 1024  # in one batch; this bounds the memory
FEWEST_STEPS = 200  # with few sentences, 8 epochs are over before anything is learned
FEWEST_DEV = 20  # with fewer held-out sentences the best epoch is a matter of luck


@dataclass(frozen=True)
class Settings:
    model: str = BASE
    epochs: int | None = None  # at most; None means 8, or more if there are few sentences
    patience: int = 2  # epochs without progress before it stops
    learning_rate: float = 5e-4
    batch: int = 32  # sentences, or fewer if they are long
    rank: int = 16
    alpha: int = 32
    dev_share: float = 0.1
    swap: float = 0.5  # how often a free text is replaced by another one, new in every epoch
    seed: int = 0


@dataclass(frozen=True)
class Example:
    prompt: list[int]
    answer: list[int]

    def __len__(self) -> int:
        return len(self.prompt) + len(self.answer)


def check(row: Row, grammar: Grammar) -> None:
    """Every answer has to be a way through the automaton, or the model could never give it."""
    if follow(grammar.start(row.request), grammar.write(row.calls)) is None:
        raise ValueError(f"{write(row.calls)} is not a possible answer to {row.request!r}")


def make_example(row: Row, prompt: Prompt, grammar: Grammar) -> Example:
    return Example(prompt(row.request), grammar.write(row.calls))


def make_batch(examples: Sequence[Example], pad: int, device: torch.device) -> tuple[Any, Any]:
    """Token ids and labels, padded on the right.

    Attention only looks to the left, so the padding cannot disturb anything and needs no mask.
    """
    # Few different sizes, because the memory for one is of little use for another.
    longest = math.ceil(max(map(len, examples)) / 8) * 8
    ids = torch.full((len(examples), longest), pad)
    labels = torch.full((len(examples), longest), IGNORE)
    for row, e in enumerate(examples):
        ids[row, : len(e)] = torch.tensor(e.prompt + e.answer)
        labels[row, len(e.prompt) : len(e)] = torch.tensor(e.answer)
    return ids.to(device), labels.to(device)


def answer_loss(model: Any, ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Cross entropy, summed over the tokens of the answers.

    The scores for all 151,936 tokens of the vocabulary are only computed where they count.
    """
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
    wanted = labels[:, 1:] != IGNORE
    scores = model.lm_head(hidden[:, :-1][wanted]).float()
    return functional.cross_entropy(scores, labels[:, 1:][wanted], reduction="sum")


class Swapper:
    """Puts other names into known sentences: "play Queen" becomes "play Nina Simone".

    A free text stands in the request word for word, so it can be exchanged in both places. This
    teaches the model to copy what it reads instead of remembering what it has seen.
    """

    def __init__(self, rows: Sequence[Row], functions: Sequence[Function], rng: random.Random):
        self.rng = rng
        self.kinds = {
            (function.name, param.name): param.name
            for function in functions
            for param in function.params
            if param.type in (Text(), ListOf(Text()))
        }
        self.pools: dict[tuple[str, bool], list[str]] = {}
        for row in rows:
            for _, name, text in self._texts(row.calls):
                pool = self.pools.setdefault((name, _is_latin(text)), [])
                if text not in pool:
                    pool.append(text)

    def _texts(self, calls: Sequence[Call]) -> list[tuple[int, str, str]]:
        found = []
        for number, call in enumerate(calls):
            for name, value in call.given.items():
                if (call.name, name) in self.kinds and value is not ...:
                    texts = value if isinstance(value, list) else [value]
                    found += [(number, name, text) for text in texts]
        return found

    def __call__(self, row: Row, share: float) -> Row:
        texts = self._texts(row.calls)
        if not texts or self.rng.random() >= share:
            return row
        request, new = row.request, {}
        for _, name, old in texts:
            other = self.rng.choice(self.pools[name, _is_latin(old)])
            swapped = request.replace(old, other)
            if request.count(old) == 1 and other not in request and stands_in(other, swapped):
                request, new[old] = swapped, other
        calls = []
        for call in row.calls:
            given = dict(call.given)
            for name, value in given.items():
                if (call.name, name) in self.kinds and value is not ...:
                    many = isinstance(value, list)
                    given[name] = [new.get(v, v) for v in value] if many else new.get(value, value)
            calls.append(Call(call.name, given, call.function))
        return replace(row, request=request, calls=calls)


def _is_latin(text: str) -> bool:
    return all(ord(char) < 0x250 for char in text)


def split_off_dev(rows: Sequence[Row], share: float, seed: int) -> tuple[list[Row], list[Row]]:
    """Set rows aside that decide when to stop. None of them has the wording of a training row."""
    chosen = set(random.Random(seed).sample(range(len(rows)), round(len(rows) * share)))
    marked = [replace(row, split="test" if n in chosen else "train") for n, row in enumerate(rows)]
    settled = without_twins(marked)
    dev = [row for row in settled if row.split == "test"]
    if len(dev) < FEWEST_DEV:
        return list(rows), []
    return [row for row in settled if row.split == "train"], dev


def train(
    functions: Sequence[Function],
    rows: Sequence[Row],
    folder: Path,
    settings: Settings = Settings(),
    source: Path | None = None,
    device: str | None = None,
    report: Callable[[str], None] = print,
    base: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """Train an adapter on `rows` and save the best state in `folder`."""
    if len(rows) < 2:
        raise ValueError(f"{len(rows)} training sentences are not enough")
    started = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(settings.seed)
    rng = random.Random(settings.seed)
    model, tokenizer = base or load_base(settings.model, pick_device(device))
    prompt, grammar = Prompt(tokenizer), Grammar(functions, tokenizer)
    for row in rows:
        check(row, grammar)
    training, held_out = split_off_dev(rows, settings.dev_share, settings.seed)
    dev = [make_example(row, prompt, grammar) for row in held_out]
    swapper = Swapper(training, functions, rng)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else grammar.end

    add_lora(model, settings.rank, settings.alpha)
    weights = [matrix for layer in lora_layers(model).values() for matrix in (layer.down, layer.up)]
    optimizer = torch.optim.AdamW(weights, weight_decay=0.0)
    steps = math.ceil(len(training) / settings.batch)  # in one epoch
    epochs = settings.epochs or max(8, math.ceil(FEWEST_STEPS / steps))
    report(f"{len(training)} sentences to learn from, {len(dev)} to decide when to stop")

    best, history = math.inf, []
    for epoch in range(1, epochs + 1):
        examples = [make_example(swapper(row, settings.swap), prompt, grammar) for row in training]
        batches = make_batches(examples, settings.batch, rng)
        total = count = 0.0
        for number, batch in enumerate(batches, 1):
            done = (epoch - 1 + number / len(batches)) / epochs
            for group in optimizer.param_groups:
                group["lr"] = settings.learning_rate * pace(done)
            ids, labels = make_batch(batch, pad, model.device)
            loss = answer_loss(model, ids, labels)
            tokens = int((labels != IGNORE).sum())
            (loss / tokens).backward()
            torch.nn.utils.clip_grad_norm_(weights, 1.0)
            optimizer.step()
            optimizer.zero_grad()
            total, count = total + loss.item(), count + tokens
        seconds = time.perf_counter() - started
        entry = {"epoch": epoch, "loss": total / count, "seconds": seconds}
        if dev:
            entry["held_out_loss"] = evaluate(model, dev, settings.batch, pad)
        history.append({key: round(value, 4) for key, value in entry.items()})
        report(
            f"epoch {epoch}  loss {entry['loss']:.4f}"
            + (f"  held out {entry['held_out_loss']:.4f}" if dev else "")
            + f"  {seconds:.0f} s"
        )
        # Without held-out rows the last epoch is as good a guess as any.
        if entry.get("held_out_loss", -epoch) < best:
            best, best_epoch = entry.get("held_out_loss", -epoch), epoch
            folder.mkdir(parents=True, exist_ok=True)
            save_lora(model, folder, settings.model, settings.rank, settings.alpha)
        elif epoch - best_epoch >= settings.patience:
            break

    info = {
        "tinycall": __version__,
        "model": settings.model,
        "revision": getattr(model.config, "_commit_hash", None),
        "source": source.name if source else None,
        "tools": [function.to_json() for function in functions],
        "training": {
            **asdict(settings),
            "sentences": len(training),
            "held_out": len(dev),
            "best_epoch": best_epoch,
            "seconds": round(time.perf_counter() - started, 1),
            "device": torch.cuda.get_device_name() if model.device.type == "cuda" else "cpu",
            "history": history,
        },
    }
    if model.device.type == "cuda":
        info["training"]["peak_memory_mb"] = torch.cuda.max_memory_reserved() // 2**20
    text = json.dumps(info, indent=1, ensure_ascii=False) + "\n"
    (folder / "tinycall.json").write_text(text, encoding="utf-8")
    return info


def make_batches(examples: Sequence[Example], size: int, rng: random.Random) -> list[list[Example]]:
    """Random batches of examples of similar length, so that there is little to pad."""
    batches: list[list[Example]] = [[]]
    for example in sorted(examples, key=lambda e: len(e) + rng.uniform(0, 8)):
        larger = [*batches[-1], example]
        if len(larger) <= size and len(larger) * max(map(len, larger)) <= MOST_TOKENS:
            batches[-1] = larger
        else:
            batches.append([example])
    rng.shuffle(batches)
    return batches


def pace(done: float) -> float:
    """The learning rate over the training: up during the first 5 %, then slowly down."""
    return min(done / 0.05, 1 - 0.9 * done)


@torch.no_grad()
def evaluate(model: Any, examples: Sequence[Example], size: int, pad: int) -> float:
    """The loss per token of the answers."""
    total = count = 0.0
    for start in range(0, len(examples), size):
        ids, labels = make_batch(examples[start : start + size], pad, model.device)
        total += answer_loss(model, ids, labels).item()
        count += int((labels != IGNORE).sum())
    return total / count
