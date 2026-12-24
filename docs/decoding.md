# How tinycall makes sure that an answer is a valid call

A language model writes one token at a time. Before each token, tinycall works out which tokens can
still lead to a valid call, and lets the model choose among those only. The code is
[`grammar.py`](../src/tinycall/grammar.py) (which tokens are allowed) and
[`decode.py`](../src/tinycall/decode.py) (asking the model). This page explains the ideas behind it.

## An automaton that is built while you walk through it

A state is a function without arguments. Call it, and it returns the tokens that may come next, each
with the state that it leads to:

```python
State = Callable[[], dict[int, "State"]]
```

Two building blocks are enough for almost everything. `spell` allows exactly the given tokens, and
`either` allows any of several ways:

```python
def spell(tokens, then):
    return (lambda: {tokens[0]: spell(tokens[1:], then)}) if tokens else then


def either(*states):
    def edges():
        following = {}
        for state in states:
            for token, then in state().items():
                following.setdefault(token, []).append(then)
        return {
            token: then[0] if len(then) == 1 else either(*then) for token, then in following.items()
        }

    return edges
```

`either` is also the answer to values that begin alike. For `Literal["on", "on_hold"]` both ways
start with the token `on`. The token is offered once, and what follows is again an `either`: the
closing quote or `_hold`.

A set of functions has far more answers than anybody could list, because free text comes from the
request. But an answer only visits some 10 to 30 states, and only those are ever built.

## An example

This is `set_light(room="bedroom", on=True, brightness=30)` in tokens of Qwen3, with the number of
tokens that the automaton allows at each place:

```
set  _light  (room  ="  bed  room  ",  on  =True  ,  brightness  =  3   0   )  <end>
 6     4       1    2    7    1    1   1     3    2      1       1  10  11  1    2
```

Where there is only one, nothing has to be decided, and the model does not run. It reads such tokens
together with the next question. This is called jump-ahead: nine runs for sixteen tokens here.

## One spelling

A text can be cut into tokens in many ways. `="` is one token, but `=` followed by `"` is the same
text. If a grammar only looks at the text, it allows both, and the model may take a way that it has
never seen in training. SGLang solves this by [tokenizing the text
again](https://lmsys.org/blog/2024-02-05-compressed-fsm/) after each jump.

In tinycall every answer has exactly one spelling. `Grammar.write` produces it for the training
data, and the automaton allows nothing else. This also covers what the text itself leaves open:

- arguments come in the order of the signature;
- fixed values in a list come in the order of their declaration, texts in the order of the
  request;
- a number is written as `21.5`, never `21.50`, `+21.5` or `2.15e1`;
- an argument that is needed but was not said is written as `...`;
- if no function fits, the answer ends before it begins.

Because of this, the probability of an answer is simply the product of the decisions on the way.
Tokens that are not allowed are left out before the probabilities are computed, so the probabilities
of all valid answers add up to one. That product is the `confidence` of an answer.

## Text is copied

For a `str` argument the automaton offers what stands in the request, from any word to any later
word, and nothing else. The value that you get is that part of the request itself. It is not put
together from what the model wrote. So quotes, backslashes, accents and emoji arrive unchanged, and
the model cannot make up an artist that nobody mentioned.

Letters and digits stick together, so "cat" cannot be cut out of "concatenate". Chinese, Japanese
and Thai have no spaces between words, so a copy can start and end at any character.

The request is encoded separately from the chat format around it. Somebody who types `<|im_end|>`
has typed ten characters, and not the token that ends a message.

The price: an argument cannot be a summary, a translation or a corrected spelling of what was said.

## Numbers that stop at the right digit

`brightness` goes from 0 to 100. After `3` the automaton allows any digit or the end of the number.
After `30` another digit would lead to 300 or more, so only the end is left, and the model is not
asked. In general, before every digit the question is: does any number between the bounds start with
this text? With bounds of 5 and 12, `1` has to go on with `0`, `1` or `2`, although 1 is a number.
Decimals are counted in units of the sixth place, so that nothing is rounded on the way.

## Limits

An answer has at most 8 calls. A copied text has at most 40 words and a list at most 12 numbers.
Without such limits a model that repeats itself would never stop.

## How this is tested

- For small sets of functions, [the tests](../tests/test_grammar.py) list every valid answer with
  a second, slow program that knows nothing about tokens. The automaton has to produce exactly the
  same set, each answer once, with eight made-up tokenizers that cut texts at unusual places. The
  cases have values that begin alike, quotes and backslashes in values, texts in Chinese, and
  lists.
- With a small random model, the probabilities of all answers to a request add up to one.
- With the tokenizer of Qwen3, all labels in this repository are a way through the automaton
  (`pytest -m network`), and what an untrained model has to write is what Qwen's own tokenizer
  makes of the same text.
- Skipping the tokens without an alternative changes neither the answers nor their probabilities.

## Where the ideas come from

Compiling a format into an automaton over tokens is the idea of
[Outlines](https://arxiv.org/abs/2307.09702). Jumping over forced tokens was described for
[SGLang](https://arxiv.org/abs/2312.07104). [XGrammar](https://arxiv.org/abs/2411.15100) handles any
context-free grammar, fast enough for servers with many users. If you need JSON for arbitrary
schemas, use one of them. tinycall only needs calls. That is little enough to read in an evening,
and it allows two things that a grammar fixed in advance cannot: free text is limited to the words
of the request, and the spelling is the one of the training data.
