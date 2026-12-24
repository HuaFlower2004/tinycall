"""Answer hundreds of requests at once, which a GPU does almost as fast as a single one.

tinycall itself answers one request at a time, like an app that uses it. The tests here have
thousands. So the model reads many texts in one go. What all of them begin with is kept in a cache:
for a model without training, these are the descriptions of the functions. The rest of every text is
short and goes through the model again for every question.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Generator, Iterable, Sequence
from typing import Any

import torch
from transformers import DynamicCache

from tinycall.decode import as_argument


class Batch:
    """Runs a model on up to `rows` texts with the same beginning."""

    @torch.inference_mode()
    def __init__(self, model: Any, beginning: Sequence[int], rows: int) -> None:
        self.model, self.rows, self.known = model, rows, len(beginning)
        self.cache = DynamicCache(config=model.config)
        self._options = as_argument(model.model, self.cache)
        self._read([beginning] * rows)

    @torch.inference_mode()
    def __call__(self, texts: Sequence[list[int]]) -> torch.Tensor:
        """The scores for the token after each text."""
        rest = [text[self.known :] for text in texts]
        hidden = self._read(rest)
        self.cache.crop(-hidden.shape[1])  # forget what is not part of the beginning
        ends = [len(text) - 1 for text in rest]
        return self.model.lm_head(hidden[range(len(rest)), ends]).float().cpu()

    def _read(self, texts: Sequence[Sequence[int]]) -> torch.Tensor:
        # Attention only looks to the left, so the zeros on the right do not disturb anything.
        ids = torch.zeros((self.rows, max(map(len, texts))), dtype=torch.long)
        for row, text in enumerate(texts):
            ids[row, : len(text)] = torch.tensor(text)
        ids = ids.to(self.model.device)
        return self.model.model(input_ids=ids, **self._options).last_hidden_state


def answer_all(batch: Batch, questions: Iterable[Generator]) -> list[Any]:
    """Like `decode`, for many requests: whenever one of them is done, the next one moves up."""
    waiting = deque(enumerate(questions))
    results = {}

    def ask(number: int, asking: Generator, scores: torch.Tensor | None) -> tuple | None:
        try:
            return number, asking, asking.send(scores)
        except StopIteration as end:
            results[number] = end.value
            return None

    active: list[tuple] = []
    while waiting or active:
        while waiting and len(active) < batch.rows:
            active += filter(None, [ask(*waiting.popleft(), None)])
        if active:
            scores = batch([tokens for _, _, tokens in active])
            steps = [
                ask(number, asking, s)
                for (number, asking, _), s in zip(active, scores, strict=True)
            ]
            active = [step for step in steps if step]
    return [results[number] for number in range(len(results))]
