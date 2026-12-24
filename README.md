# tinycall

**Write Python functions. Get a small local model that calls them.**

English | [简体中文](README.zh-CN.md)

[![CI](https://github.com/HuaFlower2004/tinycall/actions/workflows/ci.yml/badge.svg)](https://github.com/HuaFlower2004/tinycall/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

<img src="docs/assets/demo.svg" alt="A file with three functions, tinycall train, and then requests in English and Chinese that come out as calls" width="860">

Many apps need a language model for one thing only: to find out which of a dozen functions a
sentence asks for. tinycall fine-tunes a model with 0.6 billion parameters on exactly your functions.
It runs on your own machine without a network, and its answer is always a valid call.

**How often is it the right call?** @HEADLINE@

## Quick start

```sh
pip install tinycall
tinycall example               # writes home.py, a smart home, and 2,000 sentences for it
tinycall train home.py         # @TRAIN_TIME@
tinycall run home.py "it's pitch black in the kitchen"
```

Before the first release on PyPI, install it with
`pip install git+https://github.com/HuaFlower2004/tinycall`. Training wants an NVIDIA GPU with 8 GB. On
Windows, `pip` installs PyTorch without GPU support, so get it
[from pytorch.org](https://pytorch.org/get-started/locally/) first. The first training downloads
Qwen3-0.6B (1.5 GB).

## With your own functions

Annotate them, and say in the docstring what they do. This is the file from the picture:

```python
# app.py
from datetime import date, time
from typing import Literal

Room = Literal["kitchen", "bedroom", "hall"]

def set_light(room: Room, on: bool, brightness: int | None = None):
    """Switch a light on or off, or dim it to a percentage."""

def play(music: str, volume: int | None = None):
    """Play an artist, a song or a genre."""

def remind(what: str, at: time, day: date | None = None):
    """Remind me of something at a time of day."""
```

```sh
tinycall data app.py --teacher openai/gpt-5-mini --languages English,Chinese
tinycall train app.py          # writes app.tinycall/, an adapter of 20 MB
tinycall eval app.py           # what it gets right on sentences it has not seen
tinycall serve app.py          # /v1/chat/completions, for any OpenAI client
```

`tinycall data` lets a bigger model write training sentences, once. The result, `app.data.jsonl`, is
made for reading and editing: one request and its call per line. Correct what is wrong, and add
what your users really say. The teacher can be a model of OpenAI, any server with the same protocol
(`--base-url http://localhost:11434/v1` for Ollama), Claude Code (`claude-cli/haiku`), or a model from
Hugging Face on your machine (`hf/...`).

In Python:

```python
from tinycall import load

model = load("app.tinycall")
answer = model("dim the bedroom to 30")
answer[0]              # set_light(room="bedroom", on=True, brightness=30)
answer[0].arguments    # {"room": "bedroom", "on": True, "brightness": 30}
answer[0]()            # runs your function
answer.confidence      # 0 to 1
```

An answer is a list, because "lights off and play some jazz" are two calls. It is empty if no function
fits. If somebody leaves out something you need, the call says so: `answer[0].missing == ["at"]`.

Supported types: `str`, `int`, `float`, `bool`, `Literal`, `Enum`, `date`, `time`, lists of these (without
dates and times), optional arguments, and ranges as in `Annotated[int, range(0, 101)]`.

## How it works

1. **Data.** tinycall draws a random call, such as `set_light(room="hall", on=False)`, and the teacher
   writes a sentence that means it: terse, polite, with typos, as a hint, in several languages. Then
   the teacher sees only the sentence and has to find the call. The sentence is kept if both calls are
   the same. Some requests leave out a required argument on purpose, and some ask for
   things that no function can do.
2. **Training.** A LoRA adapter for Qwen3-0.6B, in [one readable file](src/tinycall/train.py). The
   model sees the request alone and learns to write the call. It never needs the descriptions of the
   functions in its prompt.
3. **Decoding.** Your signatures become an automaton over the tokens of the model. At every step the
   model can only choose among tokens that lead to a valid call. Where there is only one, it does not
   run at all. Free text can only be copied from the request, so quotes and names arrive exactly, and
   the model cannot invent an order number. [How this works](docs/decoding.md) is the part of the
   code that is most fun to read.

## Results

Three sets of functions: a smart home (8), git (12) and a support desk with many look-alikes (15).
Exactly right means the right function and all arguments. In brackets the 95 % interval.

<!-- table: arms -->
<!-- end -->

@READING@

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/curve-dark.svg">
  <img src="docs/assets/curve-light.svg" alt="Share of exactly right answers by the number of training sentences, for the three sets of functions" width="860">
</picture>

@COST@

[benchmarks/README.md](benchmarks/README.md) tells how the requests were made, has all other numbers,
and the commands to measure them again. [benchmarks/FAILURES.md](benchmarks/FAILURES.md) lists every
wrong answer.

## When to use something else

- **Your functions change every week, or there are more than a few dozen.** Then a model that reads the
  functions at run time is the better choice: a large one behind an API, or a small general one such as
  [xLAM](https://arxiv.org/abs/2406.18518). The
  [Berkeley Function Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html) compares them.
- **You need several steps, where one result decides the next call.** tinycall turns one request into
  calls and is done. [TinyAgent](https://arxiv.org/abs/2409.00608) plans such chains with a small model.
- **You want a phone app.** [FunctionGemma](https://gemma.ai/models/functiongemma/) is a base model
  with 270 million parameters that Google made for being fine-tuned like this, with guides for mobile.
- **You need JSON for any schema from any model.** Use
  [Outlines](https://github.com/dottxt-ai/outlines) or [XGrammar](https://github.com/mlc-ai/xgrammar).

That a small model fine-tuned on fixed functions does not need them in its prompt was shown by
[Octopus v2](https://arxiv.org/abs/2404.01744), and checking generated data in stages by
[APIGen](https://arxiv.org/abs/2406.18518). tinycall puts these ideas into one command and adds decoding
that only copies.

## Limitations

@LIMITS@

## Contributing

Requests that come out wrong are the most useful contribution. See [CONTRIBUTING.md](CONTRIBUTING.md).

[MIT](LICENSE). The base model, Qwen3-0.6B, is by the Qwen team under Apache 2.0. The requests by real
people are from MASSIVE 1.1 under CC BY 4.0, see [benchmarks/README.md](benchmarks/README.md#sources).
