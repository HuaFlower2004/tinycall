"""Write the drafts of benchmarks/tests/*.generated.jsonl.

    python benchmarks/write_tests.py home

The training sentences start from a call. These start from a person: a model plays somebody who uses
the app for a while and never hears about functions. Only then the model reads each message on its
own and says what it asks for. The result is a draft. The labels in the repository were read one by
one and corrected by hand; see benchmarks/README.md.
"""

import re
import sys
from pathlib import Path

from tinycall.data import Row, ask_for_calls, clean, save
from tinycall.schema import load_functions
from tinycall.teachers import Desk, open_teacher

HERE = Path(__file__).parent

APPS = {
    "home": "the assistant of a smart home. It controls lights, heating, blinds, music, alarms and "
    "timers in a kitchen, living room, bedroom, bathroom, hall and office, and it keeps the "
    "shopping list",
    "git": "a bot in a code editor that runs git for people: status, staging, commits, push and "
    "pull, branches, merging, history, diffs, the stash, and undoing commits. It can do nothing "
    "else: no pull requests, no tags, no tests",
    "support": "the chat of an online clothes shop. It can track orders, search missing parcels, "
    "change the delivery day or address, change the billing address, cancel orders, take things "
    "back or exchange them for another size, look up refunds, send invoices, redeem vouchers, "
    "change the e-mail address, reset the password, and pause or end the subscription. Order "
    "numbers look like A-10293 and refund numbers like R-5521",
}

PEOPLE = {
    "home": [
        "a nurse on night shifts who types with one hand",
        "a retired teacher who likes whole sentences",
        "a student who never uses capital letters or commas",
        "a father of three who is interrupted all the time",
        "someone who talks to the assistant and whose words are transcribed as spoken",
        "a grumpy man who hates smart homes",
        "a cook who has flour on her hands and gives orders",
        "a teenager who hints instead of asking",
        "一位在杭州租房的程序员",
        "一位说话客气的退休奶奶",
        "一个懒得打字、只发几个字的大学生",
        "一位边做饭边用语音输入的妈妈",
    ],
    "git": [
        "a junior developer in the first week of a new job",
        "a senior developer who types as little as possible",
        "a data scientist who is afraid of git",
        "a designer who only sometimes commits files",
        "a developer who has just broken something and is in a panic",
        "a team lead who wants to know what the others did",
        "someone who dictates to the editor and whose words are transcribed",
        "a hobbyist who describes what should happen and does not know the git words",
        "一位刚入职的后端实习生",
        "一位话很少的资深工程师",
        "一位不太懂 git 的产品经理",
        "一位中英文混着说的前端开发",
    ],
    "support": [
        "a woman who has waited for her parcel for two weeks",
        "a polite elderly man who writes like in a letter",
        "a student who writes from the bus without punctuation",
        "someone who bought gifts and now wants to change everything",
        "an angry customer who writes in capital letters now and then",
        "a small business owner who mostly needs paperwork",
        "a friendly customer who tells little stories around the actual wish",
        "someone who has moved to another city",
        "一位着急收快递的上班族",
        "一位经常买错尺码的顾客",
        "一位说话简短的中年男士",
        "一位第一次网购的阿姨",
    ],
}

PLAY = "You are good at imitating how different people write."

MESSAGES = """Imagine {app}.

Now imagine this person: {person}. Over a few weeks this person sends 21 messages to it, on \
different days and about different things. Write these messages exactly the way this person would, \
in the person's own language, with concrete names, numbers and times.

- 15 of them ask for one or two things that the app can do. Use all of its abilities.
- 2 ask for something it can do, but forget a detail that it needs to know.
- 4 are something else: questions, thanks, or wishes that the app cannot fulfil.

Mix all of these up. One message per line, without numbers, quotes, or any explanation."""


def main(name: str) -> None:
    functions = load_functions(HERE.parent / "examples" / f"{name}.py")
    cache = HERE / "tests" / f"{name}.teacher.sqlite"
    desk = Desk(open_teacher("claude-cli/haiku", effort="high"), cache, budget=80)
    prompts = [MESSAGES.format(app=APPS[name], person=person) for person in PEOPLE[name]]
    rows = []
    for person, text in zip(PEOPLE[name], desk.ask_all([(PLAY, p) for p in prompts]), strict=True):
        for line in text.splitlines():
            request = clean(re.sub(r"^\s*(\d+[.)]|[-*])\s+", "", line))
            if request and request not in [row.request for row in rows]:
                rows.append(Row(request, [], "test", person))
    answers = ask_for_calls(functions, desk, [row.request for row in rows], batch=7)
    unclear = 0
    for row, answer in zip(rows, answers, strict=True):
        unclear += answer is None
        row.calls = answer or []
    output = HERE / "tests" / f"{name}.generated.jsonl"
    save(rows, output)
    print(f"{output.name}: {len(rows)} messages, {unclear} without a usable label")


if __name__ == "__main__":
    main(sys.argv[1])
