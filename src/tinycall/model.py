"""The language model: a frozen base from Hugging Face with a small trained adapter on top."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen3-0.6B"
LAYERS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class Prompt:
    """The chat format around a request, as tokens.

    Training and inference both get their prompts here, so they cannot drift apart. The template is
    the one of the model. The request is encoded on its own, which has a reason: an <|im_end|> that
    somebody types is not the token that ends a message.
    """

    def __init__(self, tokenizer: Any, system: str = "", tools: Sequence[dict] = ()) -> None:
        self._tokenizer = tokenizer
        mark = "REQUEST-GOES-HERE"
        messages = [{"role": "system", "content": system}] if system else []
        text = tokenizer.apply_chat_template(
            [*messages, {"role": "user", "content": mark}],
            tools=list(tools) or None,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        before, after = text.split(mark)
        self.before: list[int] = tokenizer(before, add_special_tokens=False)["input_ids"]
        self.after: list[int] = tokenizer(after, add_special_tokens=False)["input_ids"]

    def __call__(self, request: str) -> list[int]:
        encoded = self._tokenizer(request, add_special_tokens=False, split_special_tokens=True)
        return [*self.before, *encoded["input_ids"], *self.after]


def pick_device(name: str | None = None) -> torch.device:
    return torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))


def load_base(
    name: str,
    device: torch.device,
    revision: str | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[Any, Any]:
    """Model and tokenizer. Once they are on this machine, nothing goes over the network.

    Processors are slower with half precision, even those that have instructions for it.
    """
    dtype = dtype or (torch.float32 if device.type == "cpu" else torch.bfloat16)
    where = {"revision": revision, "local_files_only": True}
    try:
        try:
            tokenizer = AutoTokenizer.from_pretrained(name, **where)
            model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **where)
        except OSError:
            where["local_files_only"] = False
            tokenizer = AutoTokenizer.from_pretrained(name, **where)
            model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **where)
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot load {name}: {str(error).splitlines()[0]}") from error
    if tokenizer.chat_template is None or tokenizer.eos_token_id is None:
        raise ValueError(f"{name} is not a chat model: it has no chat template or no end token")
    return model.to(device).eval().requires_grad_(False), tokenizer


class LoRA(nn.Module):
    """A frozen layer with a trained change (Hu et al., 2021): the product of two thin matrices.

    The thin matrices have full precision, because half precision would round away the small steps
    of the optimizer. The change is added to the weights before they are used, during training as
    well. So the finished model, where it has been added for good, computes exactly the same.
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: int) -> None:
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        device = base.weight.device
        self.down = nn.Parameter(torch.empty(rank, base.in_features, device=device))
        nn.init.kaiming_uniform_(self.down, a=5**0.5)
        # Zeros, so that training starts from the unchanged model.
        self.up = nn.Parameter(torch.zeros(base.out_features, rank, device=device))

    def weight(self) -> torch.Tensor:
        up, down = self.up.to(self.base.weight.dtype), self.down.to(self.base.weight.dtype)
        return torch.addmm(self.base.weight, up, down, alpha=self.scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return functional.linear(x, self.weight(), self.base.bias)

    def merged(self) -> nn.Linear:
        """An ordinary layer again, as fast as before training."""
        with torch.no_grad():
            self.base.weight.copy_(self.weight())
        return self.base


def add_lora(model: nn.Module, rank: int, alpha: int) -> None:
    for parent, name, layer in list(_linear_layers(model)):
        setattr(parent, name, LoRA(layer, rank, alpha))


def merge_lora(model: nn.Module) -> None:
    for parent in list(model.modules()):
        for name, layer in list(parent.named_children()):
            if isinstance(layer, LoRA):
                setattr(parent, name, layer.merged())


def lora_layers(model: nn.Module) -> dict[str, LoRA]:
    return {name: layer for name, layer in model.named_modules() if isinstance(layer, LoRA)}


def _linear_layers(model: nn.Module) -> Iterator[tuple[nn.Module, str, nn.Linear]]:
    for parent in model.modules():
        for name, layer in parent.named_children():
            if name in LAYERS and isinstance(layer, nn.Linear):
                yield parent, name, layer


# The adapter is stored the way PEFT stores it, so that other programs can load it too.


def save_lora(model: nn.Module, folder: Path, base: str, rank: int, alpha: int) -> None:
    weights = {}
    for name, layer in lora_layers(model).items():
        for part, matrix in (("lora_A", layer.down), ("lora_B", layer.up)):
            key = f"base_model.model.{name}.{part}.weight"
            # More digits than the base model has would be lost when the change is added to it.
            weights[key] = matrix.detach().to("cpu", layer.base.weight.dtype).contiguous()
    save_file(weights, folder / "adapter_model.safetensors", metadata={"format": "pt"})
    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base,
        "r": rank,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": sorted({name.rsplit(".", 1)[1] for name in lora_layers(model)}),
        "inference_mode": True,
    }
    text = json.dumps(config, indent=2) + "\n"
    (folder / "adapter_config.json").write_text(text, encoding="utf-8")


def load_lora(model: nn.Module, folder: Path) -> None:
    """Put a saved adapter into the weights of its base model."""
    config = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
    weights = load_file(folder / "adapter_model.safetensors")
    add_lora(model, config["r"], config["lora_alpha"])
    layers = lora_layers(model)
    if len(weights) != 2 * len(layers):
        raise ValueError(f"the adapter in {folder} does not fit the model it was trained for")
    with torch.no_grad():
        for name, layer in layers.items():
            layer.down.copy_(weights[f"base_model.model.{name}.lora_A.weight"])
            layer.up.copy_(weights[f"base_model.model.{name}.lora_B.weight"])
    merge_lora(model)
