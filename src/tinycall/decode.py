"""Let a model choose an answer, with the automaton from grammar.py or without it."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from transformers import DynamicCache

from tinycall.calls import Call
from tinycall.grammar import Done, State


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

    @torch.inference_mode()
    def __call__(self, tokens: Sequence[int]) -> torch.Tensor:
        """Scores for the token after these tokens. Only the new ones go through the model."""
        known = 0
        for old, new in zip(self.seen, tokens[:-1], strict=False):
            if old != new:
                break
            known += 1
        if known < len(self.seen):
            self.cache.crop(known)
        fresh = torch.tensor([tokens[known:]], device=self.model.device)
        output = self.model(input_ids=fresh, past_key_values=self.cache, logits_to_keep=1)
        self.seen = list(tokens)
        return output.logits[0, -1].float()


def decode(run: Runner, prompt: Sequence[int], state: State, jump: bool = True) -> Decoded:
    """Follow the automaton and ask the model wherever there is more than one way.

    Tokens without an alternative are added without running the model for them. They go through it
    together with the next question. `jump=False` asks for every token, to measure the difference.
    """
    tokens = list(prompt)
    confidence, passes = 1.0, 0
    while not isinstance(state, Done):
        edges = state()
        if len(edges) == 1 and jump:
            ((token, state),) = edges.items()
        else:
            choices = list(edges)
            odds = run(tokens)[choices].softmax(-1)
            passes += 1
            best = int(odds.argmax())
            confidence *= float(odds[best])
            token, state = choices[best], edges[choices[best]]
        tokens.append(token)
    return Decoded(state.calls, confidence, passes, len(run.seen))


def decode_freely(
    run: Runner, prompt: Sequence[int], end: int, longest: int = 256
) -> tuple[list[int], int]:
    """What the model writes if nobody helps it: always the most likely token."""
    tokens = list(prompt)
    while len(tokens) < len(prompt) + longest:
        token = int(run(tokens).argmax())
        if token == end:
            break
        tokens.append(token)
    return tokens[len(prompt) :], len(tokens)
