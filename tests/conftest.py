import json
import random
from pathlib import Path

import pytest
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

ROOT = Path(__file__).parent.parent
EXAMPLES = ["home", "git", "support"]

# The way Qwen splits text into words before it looks for tokens.
SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+|\s+(?!\S)|\s+"
)
CHATML = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)
CORPUS = [
    'set_light(room="kitchen", on=False)',
    '"on_hold", "on"',
    "[1, 10, 100]",
    "play some music",
]


def make_tokenizer(corpus: list[str], size: int) -> PreTrainedTokenizerFast:
    """A small tokenizer that works like Qwen's: bytes, merged into the most frequent pairs."""
    core = Tokenizer(models.BPE())
    core.normalizer = normalizers.NFC()
    core.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(SPLIT), "isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    core.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=size,
        show_progress=False,
        special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()),
    )
    core.train_from_iterator(corpus, trainer)
    return PreTrainedTokenizerFast(
        tokenizer_object=core,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        chat_template=CHATML,
    )


@pytest.fixture(scope="session")
def tokenizer():
    texts = CORPUS + [
        json.loads(line)["request"]
        for path in sorted((ROOT / "benchmarks" / "tests").glob("*.author.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    return make_tokenizer(texts, 700)


@pytest.fixture(scope="session")
def project(tokenizer, tmp_path_factory):
    """A folder with toy.py, its sentences, a base model, and the result of `tinycall train`."""
    import tiny

    from tinycall.cli import main
    from tinycall.data import save

    folder = tmp_path_factory.mktemp("项目 with space")
    (folder / "toy.py").write_text(tiny.SOURCE, encoding="utf-8")
    save(tiny.make_rows(), folder / "toy.data.jsonl")
    tiny.make_model(tokenizer).save_pretrained(folder / "base")
    tokenizer.save_pretrained(folder / "base")
    command = ["train", folder / "toy.py", "--model", folder / "base", "--device", "cpu"]
    command += ["--epochs", 110, "--learning-rate", 0.005]
    assert main([str(word) for word in command]) == 0
    return folder


@pytest.fixture(scope="session")
def caller(project):
    from tinycall import load

    return load(project / "toy.tinycall", device="cpu")


@pytest.fixture(scope="session")
def odd_tokenizers():
    """Tokenizers with merges at unusual places, learned from scrambled text."""
    found = []
    for seed in range(8):
        rng = random.Random(seed)
        text = "".join(CORPUS) + '(a="", b=1.5)]}_-hold on...\n'
        corpus = ["".join(rng.choices(text, k=rng.randint(2, 6))) for _ in range(400)]
        found.append(make_tokenizer(corpus, 259 + 40 * seed))
    return found
