"""Turn an adapter and its base into one ordinary model that other programs can run."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from tinycall.model import load_base, load_lora, pick_device


def export(folder: Path, output: Path) -> None:
    """Save merged weights and the tokenizer in the format of Hugging Face."""
    try:
        info = json.loads((folder / "tinycall.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"{folder} is not a folder made by `tinycall train`") from error
    half = torch.bfloat16
    model, tokenizer = load_base(info["model"], pick_device("cpu"), info.get("revision"), half)
    load_lora(model, folder)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    text = json.dumps(info["tools"], indent=1, ensure_ascii=False) + "\n"
    (output / "tools.json").write_text(text, encoding="utf-8")
