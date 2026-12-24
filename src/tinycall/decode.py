"""Let a model choose an answer, with the automaton from grammar.py or without it."""

from __future__ import annotations

import inspect
from collections.abc import Generator, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

import torch
from transformers import DynamicCache

from tinycall.calls import Call
from tinycall.grammar import Done, State

Result = TypeVar("Result")


@dataclass(frozen=True)
class Decoded:
    calls: list[Call]
    confidence: float  # probability of this answer among all valid ones
    passes: int  # how often the model ran
    tokens: int  # how many tokens it read or wrote, the prompt included


class Runner:
    """Runs a model on one text after the other and keeps what their beginnings have in common."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.seen: list[int] = []  # the tokens that are in the cache
        self.cache = DynamicCache(config=model.config)
        self._options = as_argument(model, self.cache) | {"logits_to_keep": 1}

    @torch.inference_mode()
    def __call__(self, tokens: Sequence[int]) -> torch.Tensor:
        """Scores for the token after these tokens. Only the new ones go through the model."""
        known = 0
        for old, new in zip(self.seen, tokens[:-1], strict=False):
            if old != new:
                break
            known += 1
        if known < len(self.seen):
            self.cache.crop(known - len(self.seen))  # negative: how many to forget
        fresh = torch.tensor([tokens[known:]], device=self.model.device)
        output = self.model(input_ids=fresh, **self._options)
        self.seen = list(tokens)
        return output.logits[0, -1].float()


def as_argument(model: Any, cache: DynamicCache) -> dict[str, Any]:
    """The cache by the name that the model has for it. transformers has changed that name."""
    names = inspect.signature(model.forward).parameters
    return {"cache" if "cache" in names else "past_key_values": cache}


def choose(
    prompt: Sequence[int], state: State, jump: bool = True
) -> Generator[list[int], torch.Tensor, Decoded]:
    """Follow the automaton, and ask wherever there is more than one way.

    This yields all tokens so far and wants to be sent the scores for the next one. Tokens without
    an alternative are added without a question, so the model reads them together with the next
    question. `jump=False` asks for every token, to measure the difference.
    """
    tokens = list(prompt)
    confidence, passes, read = 1.0, 0, 0
    while not isinstance(state, Done):
        edges = state()
        if len(edges) == 1 and jump:
            ((token, state),) = edges.items()
        else:
            passes, read = passes + 1, len(tokens)
            choices = list(edges)
            odds = (yield tokens)[choices].softmax(-1)
            best = int(odds.argmax())
            confidence *= float(odds[best])
            token, state = choices[best], edges[choices[best]]
        tokens.append(token)
    return Decoded(state.calls, confidence, passes, read)


def choose_freely(
    prompt: Sequence[int], end: int, longest: int = 256
) -> Generator[list[int], torch.Tensor, tuple[list[int], int]]:
    """What the model writes if nobody helps it: always the most likely token."""
    tokens = list(prompt)
    while len(tokens) < len(prompt) + longest:
        token = int((yield tokens).argmax())
        if token == end:
            break
        tokens.append(token)
    return tokens[len(prompt) :], len(tokens)


def decode(run: Runner, questions: Generator[list[int], torch.Tensor, Result]) -> Result:
    """Let the model answer the questions of `choose` or `choose_freely`."""
    try:
        tokens = next(questions)
        while True:
            tokens = questions.send(run(tokens))
    except StopIteration as end:
        return end.value
