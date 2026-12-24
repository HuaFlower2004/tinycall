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

**How often is it the right call?** On 158 requests that real people once made to a voice assistant, it
is right in 74%<!-- people tinycall --> of the cases. The same model before training is right in
66%<!-- people base_grammar -->, and Claude Haiku in 97%<!-- people haiku -->; both need the descriptions of all functions in
their prompt. On requests that were written to test these functions, training makes a larger difference:
87%<!-- author tinycall --> instead of 32%<!-- author base_grammar -->. [All results](#results)

## Quick start

```sh
pip install tinycall
tinycall example               # writes home.py, a smart home, and 2,000 sentences for it
tinycall train home.py         # a few minutes on a GPU
tinycall run home.py "it's pitch black in the kitchen"
```

No GPU, or no patience? The trained smart home is [a download of 16 MB][home]. Unpacked next to `home.py`,
it takes the place of `tinycall train`:

```sh
curl -LO https://github.com/HuaFlower2004/tinycall/releases/download/v0.1.0/home.tinycall.zip
python -m zipfile -e home.tinycall.zip .
tinycall run home.py "it's pitch black in the kitchen"
```

On the processor of a busy laptop (Ryzen 9 7945HX, GPU not used) the last line took 22 seconds. Most of that is
loading the model, the answer took 1.6. Without a sentence, `tinycall run home.py` stays open and reads
one request per line.

[home]: https://github.com/HuaFlower2004/tinycall/releases/download/v0.1.0/home.tinycall.zip

Before the first release on PyPI, install it with
`pip install git+https://github.com/HuaFlower2004/tinycall`. Training wants an NVIDIA GPU with 8 GB. On
Windows, `pip` installs PyTorch without GPU support, so get it
[from pytorch.org](https://pytorch.org/get-started/locally/) first. The first command that needs the
model downloads Qwen3-0.6B (1.5 GB).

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

`tinycall export app.py` merges the adapter into the base model and saves an ordinary folder that
transformers can load. The converter of [llama.cpp](https://github.com/ggml-org/llama.cpp) makes a GGUF
file out of it, without a compiler:

```sh
pip install gguf sentencepiece
python llama.cpp/convert_hf_to_gguf.py app.merged --outfile app.gguf --outtype q8_0    # 640 MB
llama-server -m app.gguf       # and "chat_template_kwargs": {"enable_thinking": false} in each request
```

There the answer is plain text such as `set_light(room="hall", on=False)`, and nothing checks it. The part
that allows only valid calls stays behind in tinycall.

Supported types: `str`, `int`, `float`, `bool`, `Literal`, `Enum`, `date`, `time`, lists of these (without
dates and times), optional arguments, and ranges as in `Annotated[int, range(0, 101)]`.

## How it works

1. **Data.** tinycall draws a random call, such as `set_light(room="hall", on=False)`, and the teacher
   writes a sentence that means it: terse, polite, with typos, as a hint, in several languages. Then
   the teacher sees only the sentence and has to find the call. The sentence is kept if both calls are
   the same. Some requests leave out a required argument on purpose, and some ask for
   things that no function can do.
2. **Training.** A LoRA adapter for Qwen3-0.6B, in two short files
   ([train.py](src/tinycall/train.py), [vary.py](src/tinycall/vary.py)). The model sees the request alone
   and learns to write the call. It never needs the descriptions of the functions in its prompt.
3. **Decoding.** Your signatures become an automaton over the tokens of the model. At every step the
   model can only choose among tokens that lead to a valid call. Where there is only one, it does not
   run at all. Free text can only be copied from the request, so quotes and names arrive exactly, and
   the model cannot invent an order number. [How this works](docs/decoding.md) is the part of the
   code that is most fun to read.

## Results

Three sets of functions: a smart home (8), git (12) and a support desk with many look-alikes (15).
Exactly right means the right function and all arguments. In brackets the 95 % interval.

<!-- table: arms -->
|  | real people<br>(158 requests) | written one by one<br>(248 requests) | written by another prompt<br>(755 requests) | tokens per request |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B, functions in the prompt | 65% (57 to 72) | 32% (27 to 38) | 45% (41 to 48) | 1,131 |
| the same, only valid calls allowed | 66% (59 to 73) | 32% (27 to 38) | 44% (41 to 48) | 1,119 |
| trained on your functions | 73% (66 to 80) | 85% (80 to 89) | 70% (66 to 73) | 29 |
| **tinycall**: trained, only valid calls allowed | 74% (67 to 80) | 87% (82 to 91) | 72% (68 to 75) | 29 |
| Claude Haiku, functions in the prompt | 97% (93 to 99) | 100% (98 to 100) | 96% (94 to 97) | not measured |
<!-- end -->

- **Training is what helps.** Where a call is needed, the share of right answers goes from
  51%<!-- people_call base_grammar --> to 74%<!-- people_call tinycall --> for real people, and from 19%<!-- author_call base_grammar --> to
  87%<!-- author_call tinycall --> for the requests written one by one. Where none of the functions fits, it goes down, from
  87%<!-- people_none base_grammar --> to 74%<!-- people_none tinycall --> for real people, because the untrained
  model often calls nothing at all.
- **The rules are for safety and speed.** Allowing only valid calls adds a point or two. But no answer is ever
  broken, and where only one token is possible, the model does not run.
- **It knows when it is unsure.** With `--min-confidence 0.9` it answers 66%<!-- answered people --> of the
  requests by real people itself, and 91%<!-- trusted people --> of these answers are right. The rest can go to a
  bigger model (`--fallback`) or back to the user.
- **Real people are harder than a teacher.** "Lower the intensity of light" switches the light off, and "please
  turn on my balcony lights" lights the bathroom, because this home has no balcony.
- **A large model is better,** if you can use one.

How many sentences does it take? More than a few hundred. With 200 of them the smart home is no better at
understanding real people than the untrained model. (Only measured for this set of functions.)

<!-- table: curve -->
| training sentences | 200 | all (about 1,770) |
| --- | ---: | ---: |
| home, real people | 61% (53 to 68) | 74% (67 to 80) |
| home, written one by one | 66% (56 to 75) | 86% (77 to 92) |
| home, written by another prompt | 55% (49 to 61) | 68% (62 to 74) |
<!-- end -->

One request takes 731<!-- cuda tinycall --> ms on the GPU of a laptop (RTX 4060, 8 GB) and
1,571<!-- cpu tinycall --> ms on 8 cores of its processor (Ryzen 9 7945HX). These are medians, and other programs
were busy on that laptop, so expect less on yours. (In the picture every command loads the model anew, and
a first request is slower.) tinycall reads and writes 29<!-- tokens tinycall --> tokens per
request instead of 1,119<!-- tokens base_grammar -->, because nobody has to tell it what the functions do. Reading the
descriptions costs the untrained model 17<!-- cuda descriptions --> ms on the GPU, which hardly matters, and
5,607<!-- cpu descriptions --> ms on the processor, which does. Training on the 2,000 sentences of a set took
6<!-- training minutes --> minutes and 6.3<!-- training gigabytes --> GB of GPU memory.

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

- **It has not met your users.** Its training sentences are written by a model, and real people put things
  differently. That is the first number on this page, and it was only measured for the smart home. Add
  what your users really say to the data file.
- **It sometimes acts when it should not.** If no function fits, it still makes a call in
  20%<!-- false tinycall --> of the cases, more often than before training (11%<!-- false base_grammar -->). Use
  `--min-confidence`, and ask back before anything that cannot be undone.
- **It copies text and never writes any.** An argument cannot be a summary, a translation or a corrected
  spelling of what was said.
- **It has no memory.** Every request is on its own, so "turn it off again" means nothing to it.
- **It knows only the functions it was trained on.** After a change of a signature it has to be trained again.
- **Most tests were not written by people.** 158 requests are from people; 1,003 were written by Claude, and
  no second person has checked the labels.
- **One base model, one laptop, one training per number.** Other base models with the same layers may
  work (`--model`), but nobody has tried. The time to train without a GPU was not measured.

## Contributing

Requests that come out wrong are the most useful contribution. See [CONTRIBUTING.md](CONTRIBUTING.md).

[MIT](LICENSE). The base model, Qwen3-0.6B, is by the Qwen team under Apache 2.0. The requests by real
people are from MASSIVE 1.1 under CC BY 4.0, see [benchmarks/README.md](benchmarks/README.md#sources).
