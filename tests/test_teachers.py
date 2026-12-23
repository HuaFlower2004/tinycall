import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from tinycall import teachers
from tinycall.teachers import Busy, ClaudeCli, Desk, TeacherError, open_teacher


class Moody:
    """Fails a few times before it answers."""

    name = "moody"
    parallel = 2

    def __init__(self, failures):
        self.failures = failures

    def ask(self, system, prompt):
        if self.failures:
            self.failures -= 1
            raise Busy("not now")
        return prompt.upper()


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(teachers.time, "sleep", lambda seconds: None)


def test_desk_insists_but_not_forever():
    assert Desk(Moody(4)).ask("", "a") == "A"
    with pytest.raises(TeacherError, match="gave up after 5 attempts: not now"):
        Desk(Moody(5)).ask("", "a")


def test_desk_answers_in_order_and_never_asks_twice(tmp_path):
    seen = []
    desk = Desk(Moody(0), tmp_path / "x.sqlite", budget=30, progress=seen.append)
    questions = [("s", f"q{n}") for n in range(30)]
    assert desk.ask_all(questions) == [f"Q{n}" for n in range(30)]
    assert desk.ask_all(questions) == [f"Q{n}" for n in range(30)]
    assert desk.asked == 30
    assert seen[-1] == "60 answers from moody"
    with pytest.raises(TeacherError, match=r"stopped after 30 questions to moody \(--budget\)"):
        desk.ask("s", "new")


@pytest.fixture
def server(monkeypatch):
    """A stand-in for an OpenAI-compatible server. Returns its address and what it has received."""
    received, replies = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append((self.path, self.headers.get("Authorization"), body))
            status, reply = replies.pop(0)
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *args):
            pass

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1", received, replies
    server.shutdown()
    server.server_close()


def test_openai_protocol(server):
    url, received, replies = server
    good = {"choices": [{"message": {"content": "hi 你好"}}]}
    replies += [(500, {}), (429, {}), (200, {"choices": []}), (200, good)]
    desk = Desk(open_teacher("qwen3:8b", url))
    assert desk.ask("be brief", "hello") == "hi 你好"
    path, key, body = received[-1]
    assert (path, key, body["model"]) == ("/v1/chat/completions", "Bearer sk-test", "qwen3:8b")
    assert body["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hello"},
    ]
    assert len(received) == 4


def test_a_wrong_key_is_not_tried_again(server):
    url, received, replies = server
    replies.append((401, {"error": "bad key"}))
    with pytest.raises(TeacherError, match=r"answered 401: .*bad key"):
        Desk(open_teacher("x", url)).ask("", "hello")
    assert len(received) == 1


def test_an_unreachable_server():
    with pytest.raises(TeacherError, match=r"no usable answer from http://127\.0\.0\.1:9/v1"):
        Desk(open_teacher("x", "http://127.0.0.1:9/v1")).ask("", "hello")


def test_claude_command(monkeypatch):
    replies = [
        {"is_error": True, "api_error_status": 529, "result": "overloaded"},
        {"is_error": False, "result": "done"},
        {"is_error": True, "api_error_status": 429, "result": "You have hit your limit"},
    ]
    runs = []

    def run(command, **options):
        system = Path(options["cwd"], "system.txt").read_text(encoding="utf-8")
        runs.append((command, options["input"].decode(), system))
        return subprocess.CompletedProcess(command, 0, json.dumps(replies.pop(0)).encode(), b"")

    monkeypatch.setattr(teachers.shutil, "which", lambda name: "claude")
    monkeypatch.setattr(teachers.subprocess, "run", run)
    desk = Desk(ClaudeCli("claude-cli/haiku", effort="low"))
    assert desk.ask("系统", "hello 你好") == "done"
    command, prompt, system = runs[-1]
    assert (prompt, system) == ("hello 你好", "系统")
    assert command[command.index("--model") + 1] == "haiku"
    assert command[command.index("--tools") + 1] == ""
    assert command[command.index("--effort") + 1] == "low"
    with pytest.raises(TeacherError, match="You have hit your limit"):
        desk.ask("", "again")
    assert len(runs) == 3


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("gpt-5", "'gpt-5' is not a teacher. Use openai/<model>"),
        ("openai/gpt-5-mini", "set OPENAI_API_KEY"),
        ("claude-cli/ha iku", "does not look like the name of a Claude model"),
    ],
)
def test_wrong_teachers(monkeypatch, name, message):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(teachers.shutil, "which", lambda name: "claude")
    with pytest.raises(TeacherError, match=message):
        open_teacher(name)


def test_no_claude(monkeypatch):
    monkeypatch.setattr(teachers.shutil, "which", lambda name: None)
    with pytest.raises(TeacherError, match="the claude command is not on the PATH"):
        open_teacher("claude-cli/haiku")
