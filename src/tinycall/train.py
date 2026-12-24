"""Fine-tune a small model on requests and their calls. The whole recipe is here and in vary.py.

The model sees a request without any description of the functions and learns to write the call. The
descriptions would cost a thousand tokens per request, and after training it does not need them.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional

from tinycall import __version__
from tinycall.calls import write
from tinycall.data import Row
from tinycall.grammar import Grammar, follow
from tinycall.model import BASE, Prompt, add_lora, load_base, lora_layers, pick_device, save_lora
from tinycall.schema import Function
from tinycall.vary import Swapper, vary

IGNORE = -100  # the label of tokens that are not part of the loss
MOST_TOKENS = 1024  # in one batch; this bounds the memory
FEWEST_STEPS = 200  # with few sentences, 8 epochs are over before anything is learned


@dataclass(frozen=True)
class Settings:
    model: str = BASE
    epochs: int | None = None  # None means 8, or more if there are few sentences
    learning_rate: float = 1e-3
    batch: int = 32  # sentences, or fewer if they are long
    rank: int = 16
    alpha: int = 32
    swap: float = 0.5  # share of sentences that get other names in them, see vary.py
    join: float = 0.1  # share of sentences that are joined with a second one
    keep: float = 0.8  # share of the learned change that is kept in the end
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
    """Minus the logarithm of the probability of the answers.

    The probability of an answer is the product over its tokens, hence the sum. It must not become
    a mean: "no call" is a single token, and the first token of every other answer would count less.
    """
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
    wanted = labels[:, 1:] != IGNORE
    # The scores for all 151,936 tokens of the vocabulary are only computed where they count.
    scores = model.lm_head(hidden[:, :-1][wanted]).float()
    return functional.cross_entropy(scores, labels[:, 1:][wanted], reduction="sum")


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
    """Train an adapter on `rows` and save it in `folder`.

    There is no early stopping. It was tried, and it did harm: a few held-out rows pick an epoch by
    luck, and the last epochs with their small steps are the ones that settle things.
    """
    if len(rows) < 2:
        raise ValueError(f"{len(rows)} training sentences are not enough")
    started = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        # At this limit PyTorch reuses what it has. Without it, Windows would go on in main memory,
        # which is many times slower.
        torch.cuda.set_per_process_memory_fraction(0.8)
    torch.manual_seed(settings.seed)
    rng = random.Random(settings.seed)
    model, tokenizer = base or load_base(settings.model, pick_device(device))
    prompt, grammar = Prompt(tokenizer), Grammar(functions, tokenizer)
    for row in rows:
        check(row, grammar)
    swapper = Swapper(rows, functions, rng)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else grammar.end

    add_lora(model, settings.rank, settings.alpha)
    weights = [matrix for layer in lora_layers(model).values() for matrix in (layer.down, layer.up)]
    optimizer = torch.optim.AdamW(weights, weight_decay=0.0)
    epochs = settings.epochs or max(8, math.ceil(FEWEST_STEPS * settings.batch / len(rows)))
    report(f"{len(rows)} sentences, {epochs} epoch{'s' if epochs > 1 else ''}")
    history = []
    for epoch in range(1, epochs + 1):
        new = vary(rows, swapper, settings.swap, settings.join)
        examples = [make_example(row, prompt, grammar) for row in new]
        batches = make_batches(examples, settings.batch, rng)
        total = 0.0
        for number, batch in enumerate(batches, 1):
            done = (epoch - 1 + number / len(batches)) / epochs
            for group in optimizer.param_groups:
                group["lr"] = settings.learning_rate * pace(done)
            loss = answer_loss(model, *make_batch(batch, pad, model.device))
            (loss / len(batch)).backward()
            torch.nn.utils.clip_grad_norm_(weights, 10.0)
            optimizer.step()
            optimizer.zero_grad()
            total += loss.item()
        seconds = time.perf_counter() - started
        history.append(round(total / len(rows), 4))
        report(f"epoch {epoch}  loss {history[-1]:.4f}  {seconds:.0f} s")
    with torch.no_grad():
        # A small step back to the base model, which has seen far more ways to say something than
        # our sentences show. It is known as WiSE-FT (Wortsman et al., 2021).
        for layer in lora_layers(model).values():
            layer.up *= settings.keep

    info = {
        "tinycall": __version__,
        "model": settings.model,
        "revision": getattr(model.config, "_commit_hash", None),
        "source": source.name if source else None,
        "tools": [function.to_json() for function in functions],
        "training": {
            **asdict(settings),
            "epochs": epochs,
            "sentences": len(rows),
            "seconds": round(time.perf_counter() - started, 1),
            "device": torch.cuda.get_device_name() if model.device.type == "cuda" else "cpu",
            "loss": history,
        },
    }
    if model.device.type == "cuda":
        info["training"]["peak_memory_mb"] = torch.cuda.max_memory_reserved() // 2**20
    folder.mkdir(parents=True, exist_ok=True)
    save_lora(model, folder, settings.model, settings.rank, settings.alpha)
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
    """The learning rate over the training: up during the first 5 %, then slowly down to nothing."""
    return min(done / 0.05, 1 - done)
