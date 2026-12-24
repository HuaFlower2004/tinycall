# Contributing

The most useful thing you can send is a request that comes out wrong. Open an issue with

1. the functions (the signatures are enough),
2. the request, word for word,
3. the call you got and the call you wanted.

Requests that people really typed are worth more than any number of generated ones.

## Setup

```sh
git clone https://github.com/HuaFlower2004/tinycall
cd tinycall
uv venv && uv pip install -e . --group dev      # add --torch-backend cpu for a small download
uv run --no-sync pytest                         # no GPU, no network, no key
uvx ruff@0.17.8 check && uvx ruff@0.17.8 format
```

`pytest -m network` checks the automaton with the tokenizer of Qwen3-0.6B, which is an 11 MB
download. `python benchmarks/tables.py --check` tells whether the tables in the READMEs still say
what the saved answers say.

## Where things are

| file | what it does |
|---|---|
| `schema.py` | reads functions from Python signatures or from OpenAI's JSON |
| `calls.py`, `dates.py` | calls as values: write, read, check, compare, run; what "friday" means |
| `words.py` | which part of a request may be copied as an argument |
| `sample.py` | draws random calls, also incomplete ones and several at once |
| `data.py` | what the teacher is told, the check of every sentence, the split by wording |
| `teachers.py`, `templates.py` | the models that can be a teacher; sentences without any model |
| `grammar.py` | all valid answers as an automaton over tokens |
| `model.py` | the base model, its chat format, the adapter |
| `train.py`, `vary.py` | the training, from rows to a saved adapter; new sentences out of known ones |
| `decode.py` | asking the model wherever the automaton leaves a choice |
| `caller.py`, `server.py`, `cli.py` | the Python API, the HTTP server, the commands |
| `evaluate.py` | counting and sorting mistakes |

Three rules hold everywhere:

- An answer has one spelling. `Grammar.write` spells it for training, and the automaton allows only
  that spelling. If you add a type, add it to the brute-force test in `tests/test_grammar.py`.
- The test requests in `benchmarks/tests` are never changed to suit a model. A wrong label is
  corrected for all models at once, and the commit says why.
- No number is typed into a README by hand. `benchmarks/tables.py` writes them.
