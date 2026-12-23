"""A random model with two layers that learns a toy task in seconds on a CPU."""

from typing import Literal

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from tinycall.calls import read
from tinycall.data import Row
from tinycall.schema import from_python
from tinycall.train import Settings

DONE = []  # what the functions below were called with


def set_light(room: Literal["hall", "kitchen"], on: bool):
    """Switch a light on or off."""
    DONE.append((room, on))
    return f"{room} {on}"


def play(music: str):
    """Play music."""
    DONE.append(music)


FUNCTIONS = [from_python(set_light), from_python(play)]
SETTINGS = Settings(epochs=30, learning_rate=5e-3, batch=8, dev_share=0.0)


def make_rows() -> list[Row]:
    rows = []
    for room in ("hall", "kitchen"):
        for on, word in ((True, "on"), (False, "off")):
            for text in (
                f"{room} light {word}",
                f"turn {word} the {room} light",
                f"light {word} in the {room}",
                f"please switch the light in the {room} {word}",
                f"{word} with the {room} light",
            ):
                rows.append(Row(text, read(f"set_light(room='{room}', on={on})")))
    for name in ("Queen", "Abba", "Blur", "Oasis", "Nina Simone", "Bach", "Miles Davis", "周杰伦"):
        for text in (f"play {name}", f"put on some {name}", f"i want to hear {name}"):
            rows.append(Row(text, read(f"play(music='{name}')")))
    for text in ("hello", "thanks", "what time is it", "tell me a joke", "is it raining"):
        rows.append(Row(text, []))
    return rows


def make_model(tokenizer) -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=len(tokenizer),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        tie_word_embeddings=True,
    )
    return Qwen3ForCausalLM(config).eval().requires_grad_(False)
