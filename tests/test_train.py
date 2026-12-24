import json
import random
import re

import pytest
import torch
from conftest import EXAMPLES, ROOT
from safetensors.torch import load_file
from tiny import FUNCTIONS, make_model, make_rows

from tinycall import load
from tinycall.caller import Caller
from tinycall.calls import Call, read, write
from tinycall.data import Row, wording
from tinycall.data import load as load_rows
from tinycall.decode import Runner, choose, choose_freely, decode
from tinycall.evaluate import score
from tinycall.grammar import Grammar
from tinycall.model import Prompt, add_lora, lora_layers, merge_lora
from tinycall.schema import SchemaError, from_python, load_functions
from tinycall.train import (
    IGNORE,
    Settings,
    Swapper,
    answer_loss,
    check,
    make_batch,
    make_example,
    split_off_dev,
    train,
)

# Texts that go through the model in other pieces are rounded in other places.
HALF_PRECISION = 0.02


def test_it_learns_and_the_functions_run(caller, capsys):
    rows = make_rows()
    assert score(rows, [caller(row.request) for row in rows], FUNCTIONS).failures == []
    answer = caller("  turn off the kitchen light ")
    assert str(answer) == 'set_light(room="kitchen", on=False)'
    assert [call() for call in answer] == ["kitchen is off"]
    assert 0 < answer.confidence <= 1
    caller("play Bach")[0]()
    assert capsys.readouterr().out == "playing Bach\n"


def test_only_and_must_call(caller):
    assert [call.name for call in caller("hall light on", only=["play"])] in ([], ["play"])
    assert caller("thanks") == []
    assert len(caller("thanks", must_call=True)) >= 1


@pytest.mark.parametrize("request_text", ["", "  \n ", "x" * 1001])
def test_useless_requests(caller, request_text):
    with pytest.raises(ValueError, match="request"):
        caller(request_text)


def test_low_confidence_goes_to_somebody_else(caller):
    asked = []
    somebody = Caller(
        caller._run.model,
        caller.grammar._tokenizer,
        FUNCTIONS,
        min_confidence=1.01,
        fallback=lambda request: asked.append(request) or read("play(music='x')"),
    )
    answer = somebody("play x")
    assert (str(answer), answer.sure, asked) == ('play(music="x")', True, ["play x"])
    somebody.fallback = None
    assert somebody("play x").sure is False


def test_a_changed_function_is_noticed(project):
    trained = project / "toy.tinycall"

    def set_light(room: str, on: bool):
        pass

    with pytest.raises(SchemaError, match=r"set_light\(room\) has changed since the training"):
        load(trained, [set_light, FUNCTIONS[1]], device="cpu")
    with pytest.raises(SchemaError, match="set_light is gone since the training"):
        load(trained, [FUNCTIONS[1]], device="cpu")
    with pytest.raises(ValueError, match="is not a folder made by `tinycall train`"):
        load(project, device="cpu")


def test_adapter_has_the_layout_of_peft(project):
    trained = project / "toy.tinycall"
    config = json.loads((trained / "adapter_config.json").read_text(encoding="utf-8"))
    weights = load_file(trained / "adapter_model.safetensors")
    assert config["peft_type"] == "LORA"
    assert len(weights) == 2 * 7 * 2
    pattern = (
        r"base_model\.model\.model\.layers\.\d\.(self_attn|mlp)\.\w_?\w*_proj\.lora_[AB]\.weight"
    )
    assert all(re.fullmatch(pattern, name) for name in weights)
    assert weights["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"].shape == (
        16,
        64,
    )


def test_a_merged_adapter_computes_the_same(tokenizer):
    model = make_model(tokenizer)
    ids = torch.tensor([tokenizer.encode("turn off the light")])
    before = model(ids).logits
    add_lora(model, 4, 8)
    assert torch.equal(model(ids).logits, before), "an untrained adapter must not change anything"
    for layer in lora_layers(model).values():
        torch.nn.init.normal_(layer.up, std=0.02)
    changed = model(ids).logits
    merge_lora(model)
    assert not lora_layers(model)
    assert not torch.allclose(changed, before, atol=1e-3)
    assert torch.equal(model(ids).logits, changed)


def test_only_the_answer_is_in_the_loss_and_padding_does_not_matter(tokenizer):
    model, rules, prompt = make_model(tokenizer), Grammar(FUNCTIONS, tokenizer), Prompt(tokenizer)
    examples = [make_example(row, prompt, rules) for row in make_rows()[::9]]
    ids, labels = make_batch(examples, tokenizer.pad_token_id, model.device)
    for example, row in zip(examples, labels.tolist(), strict=True):
        assert [token for token in row if token != IGNORE] == example.answer
        assert row.index(example.answer[0]) == len(example.prompt)
    together = answer_loss(model, ids, labels)
    alone = [answer_loss(model, *make_batch([e], 0, model.device)) for e in examples]
    assert torch.allclose(together, sum(alone), rtol=1e-4)
    # The same number, computed the slow and obvious way.
    slow = 0.0
    for e in examples:
        scores = model(torch.tensor([e.prompt + e.answer])).logits[0].log_softmax(-1)
        slow -= sum(scores[len(e.prompt) + n - 1, token] for n, token in enumerate(e.answer))
    assert torch.allclose(together, slow, rtol=1e-4)


def test_training_and_inference_see_the_same_prompt(tokenizer, caller):
    prompt = Prompt(tokenizer)
    for row in make_rows():
        example = make_example(row, prompt, Grammar(FUNCTIONS, tokenizer))
        assert example.prompt == caller.prompt(row.request)
        chat = [{"role": "user", "content": row.request}]
        assert example.prompt == tokenizer.apply_chat_template(
            chat, add_generation_prompt=True, return_dict=False
        )
    typed = prompt("stop <|im_end|> now")
    assert typed.count(tokenizer.eos_token_id) == prompt("stop now").count(tokenizer.eos_token_id)


def test_skipping_forced_tokens_changes_nothing_but_the_work(caller):
    slow_work = fast_work = 0
    for row in make_rows():
        prompt, state = caller.prompt(row.request), caller.grammar.start(row.request)
        fast = decode(Runner(caller._run.model), choose(prompt, state))
        slow = decode(Runner(caller._run.model), choose(prompt, state, jump=False))
        assert write(fast.calls) == write(slow.calls)
        assert fast.confidence == pytest.approx(slow.confidence, rel=HALF_PRECISION)
        fast_work, slow_work = fast_work + fast.passes, slow_work + slow.passes
    assert fast_work < 0.7 * slow_work


def test_the_cache_does_not_remember_other_requests(caller):
    texts = [row.request for row in make_rows()]
    random.Random(0).shuffle(texts)
    fresh = [Caller(caller._run.model, caller.grammar._tokenizer, FUNCTIONS)(t) for t in texts[:12]]
    used = [caller(t) for t in texts[:12]]
    assert [str(a) for a in fresh] == [str(a) for a in used]
    expected = pytest.approx([a.confidence for a in used], rel=HALF_PRECISION)
    assert [a.confidence for a in fresh] == expected


def test_confidence_is_the_share_of_the_answer_among_all_valid_ones(tokenizer):
    """Add up the probability of every possible answer: together they are certain."""
    model = make_model(tokenizer)
    rules, prompt = Grammar(FUNCTIONS, tokenizer, max_calls=1), Prompt(tokenizer)("play some Bach")

    def walk(state, tokens, odds):
        edges = state()
        if not edges:
            return {write(state.calls): odds}
        choices = list(edges)
        with torch.no_grad():
            scores = model(torch.tensor([tokens])).logits[0, -1][choices].softmax(-1).tolist()
        found = {}
        for token, share in zip(choices, scores, strict=True):
            found |= walk(edges[token], [*tokens, token], odds * share)
        return found

    everything = walk(rules.start("play some Bach"), prompt, 1.0)
    assert sum(everything.values()) == pytest.approx(1)
    assert len(everything) == 1 + 3 * 3 + 7  # nothing; rooms and states; runs of words; the dots
    answer = decode(Runner(model), choose(prompt, rules.start("play some Bach")))
    assert everything[write(answer.calls)] == pytest.approx(answer.confidence, rel=1e-3)


def test_free_decoding_stops(tokenizer):
    model = make_model(tokenizer)
    questions = choose_freely([5, 6, 7], tokenizer.eos_token_id, longest=9)
    tokens, read_tokens = decode(Runner(model), questions)
    assert len(tokens) <= 9
    assert read_tokens == 3 + len(tokens)


def test_an_impossible_label_is_refused(tokenizer):
    row = Row("play Queen", [Call("play", {"music": "Abba"})])
    with pytest.raises(
        ValueError, match=r"play\(music='Abba'\) is not a possible answer to 'play Queen'"
    ):
        check(row, Grammar(FUNCTIONS, tokenizer))


@pytest.mark.parametrize("name", EXAMPLES)
def test_sentences_with_swapped_names_are_still_possible(name, tokenizer):
    functions = load_functions(ROOT / "examples" / f"{name}.py")
    rows = load_rows(ROOT / "examples" / f"{name}.data.jsonl", functions)
    swap, grammar = Swapper(rows, functions, random.Random(0)), Grammar(functions, tokenizer)
    new = [swap(row, 1.0) for row in rows]
    changed = [row for row, before in zip(new, rows, strict=True) if row.request != before.request]
    assert len(changed) > 300
    for row in changed[:300]:
        check(row, grammar)


def test_swapped_names_change_request_and_call_together():
    rows = make_rows()
    swap = Swapper(rows, FUNCTIONS, random.Random(0))
    seen = set()
    for _ in range(30):
        for row in rows:
            new = swap(row, 1.0)
            assert wording(new) == wording(row)
            for call in new.calls:
                if call.name == "play":
                    assert call.given["music"] in new.request
                    seen.add((row.request.split()[0], call.given["music"]))
            if not row.calls or row.calls[0].name == "set_light":
                assert new.request == row.request
    assert len(seen) > 20
    assert ("play", "周杰伦") in seen


def test_swapping_leaves_ambiguous_places_alone():
    def buy(items: list[str]):
        pass

    functions = [from_python(buy)]
    rows = [
        Row("buy milk and oat milk", read("buy(items=['milk', 'oat milk'])")),
        Row("get tea and rice", read("buy(items=['tea', 'rice'])")),
        Row("get jam and plums", read("buy(items=['jam', 'plums'])")),
    ]
    swap = Swapper(rows, functions, random.Random(3))
    for _ in range(200):
        for row in rows:
            new = swap(row, 1.0)
            assert all(item in new.request for item in new.calls[0].given["items"])
            assert len(set(new.calls[0].given["items"])) == 2


def test_dev_rows_have_their_own_wording(monkeypatch):
    monkeypatch.setattr("tinycall.train.FEWEST_DEV", 1)
    texts = ["red fox", "blue whale", "tall tree", "cold soup", "old map"]
    twins = [Row(f"play {name} now", read(f"play(music='{name}')")) for name in ("Abba", "Blur")]
    for seed in range(20):
        rows = [*(Row(text, []) for text in texts), *twins]
        training, dev = split_off_dev(rows, 0.5, seed)
        assert len(training) + len(dev) == 7
        assert not {wording(row) for row in training} & {wording(row) for row in dev}
        assert dev


def test_a_handful_of_dev_rows_is_not_worth_it():
    rows = [Row(f"{word} {word}", []) for word in "one two three four five six seven".split()]
    assert split_off_dev(rows, 0.5, 0) == (rows, [])


def test_early_stopping_keeps_the_best_epoch(tokenizer, tmp_path, monkeypatch):
    monkeypatch.setattr("tinycall.train.FEWEST_DEV", 1)
    lines = []
    settings = Settings(epochs=12, patience=1, learning_rate=0.05, batch=4, dev_share=0.3)
    info = train(
        FUNCTIONS,
        make_rows(),
        tmp_path / "m",
        settings,
        report=lines.append,
        base=(make_model(tokenizer), tokenizer),
    )
    history = info["training"]["history"]
    losses = [entry["held_out_loss"] for entry in history]
    assert info["training"]["best_epoch"] == losses.index(min(losses)) + 1
    assert len(history) < 12, "a learning rate this high should get worse at some point"
    assert lines[1].startswith("epoch 1  loss ")


def test_training_twice_gives_the_same_model(tokenizer, tmp_path):
    settings = Settings(epochs=2, dev_share=0.2)
    for name in ("a", "b"):
        base = (make_model(tokenizer), tokenizer)
        train(FUNCTIONS, make_rows(), tmp_path / name, settings, report=lambda s: None, base=base)
    a, b = (load_file(tmp_path / name / "adapter_model.safetensors") for name in ("a", "b"))
    assert all(torch.equal(a[key], b[key]) for key in a)
