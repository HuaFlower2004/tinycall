# Benchmarks

Everything here can be run again. The tables below are written by `python benchmarks/tables.py` from
the answers in [`results`](results); no number in them is typed by hand. The complete list of wrong
answers is in [`FAILURES.md`](FAILURES.md).

```sh
python benchmarks/run.py curve        # train and test: needs a GPU with 8 GB
python benchmarks/run.py base         # the untrained model, functions in the prompt
python benchmarks/run.py teacher      # Claude Haiku, functions in the prompt: needs Claude Code
python benchmarks/speed.py --device cuda
python benchmarks/speed.py --device cpu --threads 8
python benchmarks/tables.py
```

## The requests

There are three sets of functions: [a smart home](../examples/home.py) (8 functions),
[git](../examples/git.py) (12) and [a support desk](../examples/support.py) (15, several of them easy
to confuse). Each has 2,000 sentences by Claude Haiku, of which two were deleted by hand, because the
model had put something into them that looked like the data of a real person. About 1,770 are for
training and the rest is held out. Those held-out sentences come from the same prompt as the training
data, so they say little about real use. The tests below do not.

**Real people** (158, home only). A random sample from the test part of
[MASSIVE 1.1](https://github.com/alexa/massive), 97 in English and 61 in Chinese. Crowd workers wrote
these requests to a voice assistant, years before tinycall. The sample takes a fixed number from each
of nine kinds of requests that the home can serve (lights, music, alarms, lists) and 38 from all other
kinds. No sampled request was left out, however strange. MASSIVE knows nothing about our functions, so
the labels are ours. Half of the requests are vague ("lower the lights"), and there every answer that
can be defended counts as right.

**Written one by one** (248). By the author of this code, before any model was trained. The author
is Claude Opus 5.6, a coding agent. So these requests are not samples of its output for some prompt, but they
are not from a human either.

**Written by another prompt** (755). Claude Haiku played twelve different people per app, and never saw the
functions ([`write_tests.py`](write_tests.py)). A second question drafted the labels, and the coding agent
read and corrected each of them. 23 drafts were wrong. In 203 cases it added further answers that are
right as well. The drafts are by Haiku, so this column flatters Haiku. Invented e-mail
addresses got the domains example.com, .org and .net.

No request and no label was changed after a model had been tested.

**What was known while the training was developed.** The settings of the training were compared on
held-out sentences of the home and the git set, and on the home requests by the other prompt. An early
model was also tested on the other two home tests. It had trouble with several requests in one
message, and since then the training joins some sentences. So the home results may be a little too
good. The git and support tests were not used for any decision.

## What counts as right

An answer is right if it calls the right functions with the right values for all arguments. Defaults
may be written or left out, "friday" is the same as the date of that Friday, and capital letters in
free text do not matter. If nobody said a required argument, the right answer is `...` for it. If no
function fits, the right answer is no call. Behind every share stands the 95 % interval (Wilson). It
covers the choice of the requests, and nothing else: every model was trained once, and how much the
result changes from one training to the next was not measured.

<!-- table: sets -->
|  | requests | untrained | untrained, grammar | trained | tinycall | Haiku |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| home, real people | 158 | 65% (57 to 72) | 66% (59 to 73) | 73% (66 to 80) | 74% (67 to 80) | 97% (93 to 99) |
| home, written one by one | 86 | 34% (25 to 44) | 36% (27 to 47) | 85% (76 to 91) | 86% (77 to 92) | 99% (94 to 100) |
| home, written by another prompt | 251 | 46% (40 to 52) | 49% (43 to 56) | 67% (61 to 72) | 68% (62 to 74) | 95% (91 to 97) |
| git, written one by one | 84 | 37% (27 to 48) | 35% (25 to 45) | 79% (69 to 86) | 81% (71 to 88) | 100% (96 to 100) |
| git, written by another prompt | 252 | 53% (47 to 59) | 50% (43 to 56) | 69% (64 to 75) | 71% (65 to 76) | 96% (92 to 98) |
| support, written one by one | 78 | 26% (17 to 36) | 26% (17 to 36) | 92% (84 to 96) | 95% (88 to 98) | 100% (95 to 100) |
| support, written by another prompt | 252 | 36% (30 to 42) | 34% (28 to 40) | 73% (67 to 78) | 76% (71 to 81) | 98% (95 to 99) |
<!-- end -->

"Untrained" is Qwen3-0.6B with the functions in its prompt, in the format it was made for. "Grammar"
means that only valid calls are allowed. "Trained" is our model without the grammar, "tinycall" with it.

Many requests ask for something that no function can do, and the right answer is to call nothing. A
model that often calls nothing looks good there, and the untrained one is like that. So here are the
two kinds on their own:

<!-- table: parts -->
|  | requests | untrained | untrained, grammar | trained | tinycall | Haiku |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| real people, a call is right | 90 | 49% (39 to 59) | 51% (41 to 61) | 73% (63 to 81) | 74% (65 to 82) | 98% (92 to 99) |
| real people, no call is right | 68 | 87% (77 to 93) | 87% (77 to 93) | 74% (62 to 83) | 74% (62 to 83) | 96% (88 to 98) |
| written one by one, a call is right | 206 | 19% (15 to 25) | 19% (15 to 25) | 86% (81 to 90) | 87% (82 to 91) | 100% (97 to 100) |
| written one by one, no call is right | 42 | 95% (84 to 99) | 95% (84 to 99) | 81% (67 to 90) | 86% (72 to 93) | 100% (92 to 100) |
| written by another prompt, a call is right | 581 | 32% (29 to 36) | 31% (28 to 35) | 67% (64 to 71) | 70% (66 to 74) | 96% (94 to 97) |
| written by another prompt, no call is right | 174 | 87% (82 to 92) | 87% (82 to 92) | 77% (70 to 83) | 78% (71 to 83) | 98% (94 to 99) |
<!-- end -->

The right functions, whatever the arguments:

<!-- table: names -->
|  | requests | untrained | untrained, grammar | trained | tinycall | Haiku |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| home, real people | 158 | 85% (79 to 90) | 85% (79 to 90) | 89% (83 to 93) | 89% (83 to 93) | 99% (97 to 100) |
| home, written one by one | 86 | 55% (44 to 65) | 56% (45 to 66) | 94% (87 to 97) | 94% (87 to 97) | 100% (96 to 100) |
| home, written by another prompt | 251 | 75% (69 to 80) | 76% (70 to 81) | 83% (78 to 87) | 83% (78 to 87) | 96% (93 to 98) |
| git, written one by one | 84 | 54% (43 to 64) | 46% (36 to 57) | 86% (77 to 92) | 87% (78 to 93) | 100% (96 to 100) |
| git, written by another prompt | 252 | 72% (66 to 77) | 66% (60 to 71) | 78% (72 to 82) | 78% (73 to 83) | 96% (93 to 98) |
| support, written one by one | 78 | 29% (21 to 40) | 27% (18 to 38) | 96% (89 to 99) | 97% (91 to 99) | 100% (95 to 100) |
| support, written by another prompt | 252 | 46% (40 to 53) | 42% (37 to 49) | 87% (82 to 90) | 85% (80 to 89) | 99% (97 to 100) |
<!-- end -->

Calls although no function fits (lower is better, without the requests where a call can be defended):

<!-- table: false calls -->
|  | requests | untrained | untrained, grammar | trained | tinycall | Haiku |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| home, real people | 48 | 10% (5 to 22) | 10% (5 to 22) | 23% (13 to 37) | 23% (13 to 37) | 2% (0 to 11) |
| home, written one by one | 15 | 7% (1 to 30) | 7% (1 to 30) | 20% (7 to 45) | 20% (7 to 45) | 0% (0 to 20) |
| home, written by another prompt | 49 | 4% (1 to 14) | 4% (1 to 14) | 8% (3 to 19) | 8% (3 to 19) | 4% (1 to 14) |
| git, written one by one | 14 | 0% (0 to 22) | 7% (1 to 31) | 36% (16 to 61) | 21% (8 to 48) | 0% (0 to 22) |
| git, written by another prompt | 72 | 25% (16 to 36) | 26% (18 to 38) | 39% (28 to 50) | 40% (30 to 52) | 1% (0 to 7) |
| support, written one by one | 13 | 0% (0 to 23) | 0% (0 to 23) | 0% (0 to 23) | 0% (0 to 23) | 0% (0 to 23) |
| support, written by another prompt | 47 | 0% (0 to 8) | 0% (0 to 8) | 4% (1 to 14) | 4% (1 to 14) | 0% (0 to 8) |
<!-- end -->

## How many sentences does it take?

One training each, and only for the smart home. With few sentences the model reads each of them more
often, so that every training has at least 200 steps. `run.py curve` also takes the sizes 50 and 800;
they were not measured.

<!-- table: curve -->
| training sentences | 200 | all (about 1,770) |
| --- | ---: | ---: |
| home, real people | 61% (53 to 68) | 74% (67 to 80) |
| home, written one by one | 66% (56 to 75) | 86% (77 to 92) |
| home, written by another prompt | 55% (49 to 61) | 68% (62 to 74) |
<!-- end -->

## Without a teacher

`--teacher templates` sticks the names of functions and arguments together. It needs no model, and
this is what the home model learns from 2,000 of such sentences. Real people seem to get along with it,
but only because it calls nothing so often: where a call is right, it finds
54%<!-- people_call templates --> of them, and 7%<!-- author_call templates --> of those that were written one by one.

<!-- table: templates -->
|  | templates | Claude Haiku as teacher |
| --- | ---: | ---: |
| home, real people | 71% (63 to 77) | 74% (67 to 80) |
| home, written one by one | 23% (16 to 33) | 86% (77 to 92) |
| home, written by another prompt | 35% (30 to 42) | 68% (62 to 74) |
<!-- end -->

## What goes wrong

The kinds of mistakes of tinycall, each with its shortest request:

<!-- table: mistakes -->
|  | real people (158) | written one by one (248) | written by another prompt (755) |
| --- | ---: | ---: | ---: |
| wrong number of calls<br>"stash this and go to main" gave `stash(action='save')` | 2 | 3 | 74 |
| called a function although none fits<br>"tag this as v2.0" gave `commit(message='v2.0')` | 18 | 6 | 39 |
| optional argument too many or too few<br>"pull but put my stuff on top" gave `pull()` | 0 | 6 | 30 |
| wrong function<br>"take me back to develop" gave `undo_commits()` | 3 | 5 | 15 |
| made up something that was not said<br>"turn off overhead light" gave `set_light(room='hall', on=False)` | 5 | 0 | 15 |
| wrong value: true or false<br>"dim the light to 40" gave `set_light(room=..., on=False, brightness=40)` | 8 | 1 | 6 |
| called nothing<br>"am I clean?" gave `no_call` | 0 | 4 | 9 |
| wrong value: list<br>"add milk eggs and bread to the shopping list" gave `add_to_shopping_list(items=['milk eggs', 'bread'])` | 1 | 1 | 9 |
| wrong value: fixed value<br>"pull all the blinds up" gave `set_blinds(room='everywhere', position='closed')` | 1 | 2 | 5 |
| asked for something that was said<br>"no lights in the kitchen" gave `set_light(room='kitchen', on=...)` | 3 | 1 | 2 |
| wrong value: text<br>"can you play Hey Jude by the Beatles" gave `play(music='Hey Jude', volume=100)` | 0 | 1 | 5 |
| wrong value: time<br>"wake me at quarter to seven" gave `set_alarm(at='18:45')` | 0 | 1 | 3 |
| wrong value: number<br>"计时一刻钟" gave `start_timer(minutes=1)` | 0 | 1 | 0 |
| wrong value: date<br>"A-10315那个东西，星期五我要去医院，能不能改成星期六上午送" gave `change_delivery_day(order='A-10315', day='tuesday')` | 0 | 0 | 1 |
<!-- end -->

## How far can the confidence be trusted?

If tinycall only answers above a limit (`--min-confidence`) and leaves the rest to somebody else, this
is what it still answers, and how much of that is right:

<!-- table: confidence -->
| confidence at least | 0 | 0.5 | 0.8 | 0.9 | 0.95 | 0.99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| real people | 100%, 74% right | 91%, 79% right | 75%, 87% right | 66%, 91% right | 55%, 92% right | 41%, 97% right |
| written one by one | 100%, 87% right | 97%, 90% right | 90%, 92% right | 83%, 93% right | 80%, 93% right | 71%, 94% right |
| written by another prompt | 100%, 72% right | 88%, 79% right | 70%, 87% right | 62%, 90% right | 53%, 93% right | 40%, 96% right |
<!-- end -->

## Training

<!-- table: training -->
| set | training sentences | epochs | seconds | memory |
| --- | ---: | ---: | ---: | ---: |
| home | 200 | 32 | 163 | 6.4 GB |
| home | 1779 | 8 | 348 | 6.3 GB |
| git | 1758 | 8 | 311 | 6.2 GB |
| support | 1761 | 8 | 450 | 6.3 GB |
<!-- end -->

## Speed

One request at a time, the first requests of the home set that were written one by one, on a laptop with an
RTX 4060 (8 GB) and a Ryzen 9 7945HX, of which 8 cores were used. Other programs kept that laptop busy, so
the times are higher than they have to be. "Nothing cached" is a server that has to read the descriptions
of the functions again for every request. "No jumps" asks the model for every token, also where only one
is possible. The untrained model runs less often because it often declines at once.

<!-- table: speed -->
|  | median ms | 90% within ms | model runs | tokens |
| --- | ---: | ---: | ---: | ---: |
| cuda, untrained, grammar | 448 | 1091 | 4.9 | 934 |
| cuda, untrained, free | 2584 | 3559 | 23.3 | 942 |
| cuda, untrained, grammar, nothing cached | 464 | 1070 | 4.9 | 934 |
| cuda, trained, grammar | 731 | 1121 | 6.9 | 31 |
| cuda, trained, grammar, no jumps | 1503 | 2145 | 11.6 | 31 |
| cuda, trained, free | 1372 | 1936 | 11.5 | 31 |
| cpu, untrained, grammar | 1440 | 3185 | 4.9 | 934 |
| cpu, untrained, free | 6323 | 8434 | 23.3 | 942 |
| cpu, untrained, grammar, nothing cached | 7047 | 8272 | 4.9 | 934 |
| cpu, trained, grammar | 1571 | 2058 | 7.7 | 33 |
| cpu, trained, grammar, no jumps | 2601 | 3376 | 12.8 | 33 |
| cpu, trained, free | 2607 | 3295 | 12.7 | 33 |
<!-- end -->

## Sources

`tests/home.people.jsonl` contains requests from MASSIVE 1.1 (FitzGerald et al.,
[arXiv 2204.08582](https://arxiv.org/abs/2204.08582)), whose English part comes from SLURP (Bastianelli et
al., [EMNLP 2020](https://aclanthology.org/2020.emnlp-main.588/)). Both are licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The requests are unchanged, the labels were
added, and `id` is the number in MASSIVE.
