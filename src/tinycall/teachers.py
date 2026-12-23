"""Bigger models that write training data, or answer when the small one is not sure.

openai/gpt-5-mini                 any model of OpenAI, with OPENAI_API_KEY
qwen3:8b --base-url http://localhost:11434/v1     any server that speaks the same protocol
claude-cli/haiku                  Claude Code, with your login
hf/Qwen/Qwen3-4B                  a model from Hugging Face, on this machine
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
import re
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

ATTEMPTS = 5
OPENAI = "https://api.openai.com/v1"


class TeacherError(RuntimeError):
    """The teacher cannot answer, and asking again will not help."""


class Busy(Exception):
    """The teacher could not answer this time."""


class Teacher(Protocol):
    name: str
    parallel: int

    def ask(self, system: str, prompt: str) -> str: ...


def open_teacher(
    name: str, base_url: str | None = None, effort: str | None = None, timeout: float = 300
) -> Teacher:
    if name.startswith("claude-cli/"):
        return ClaudeCli(name, effort, timeout)
    if name.startswith("hf/"):
        return Local(name)
    if base_url is None and not name.startswith("openai/"):
        raise TeacherError(
            f"{name!r} is not a teacher. Use openai/<model>, claude-cli/<model>, hf/<model>, "
            "templates, or a model name together with --base-url"
        )
    return OpenAICompatible(name, base_url or OPENAI, timeout)


class OpenAICompatible:
    """POST /chat/completions, with OPENAI_API_KEY if it is set. Local servers need no key."""

    parallel = 4

    def __init__(self, name: str, base_url: str, timeout: float = 300) -> None:
        self.name = name
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.timeout = timeout
        self.key = os.environ.get("OPENAI_API_KEY", "")
        if base_url == OPENAI and not self.key:
            raise TeacherError("set OPENAI_API_KEY to use a model of OpenAI")

    def ask(self, system: str, prompt: str) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        body = json.dumps({"model": self.name.removeprefix("openai/"), "messages": messages})
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        request = urllib.request.Request(self.url, body.encode(), headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.load(response)["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as error:
            said = f"{self.url} answered {error.code}: {error.read(300).decode('utf-8', 'replace')}"
            if error.code in (408, 409, 429) or error.code >= 500:
                raise Busy(said) from error
            raise TeacherError(said) from error
        except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
            raise Busy(f"no usable answer from {self.url}: {error}") from error


class ClaudeCli:
    """The ``claude`` command, without tools, settings, memory or anything else of a session."""

    parallel = 3

    def __init__(self, name: str, effort: str | None = None, timeout: float = 300) -> None:
        self.name = name + (f"@{effort}" if effort else "")
        self.timeout = timeout
        program = shutil.which("claude")
        if not program:
            raise TeacherError("the claude command is not on the PATH; is Claude Code installed?")
        model = name.removeprefix("claude-cli/")
        if not re.fullmatch(r"[\w.:-]+", model):
            raise TeacherError(f"{model!r} does not look like the name of a Claude model")
        self.command = [program, "-p", "--model", model, "--output-format", "json"]
        self.command += ["--tools", "", "--strict-mcp-config", "--setting-sources", ""]
        self.command += ["--no-session-persistence", "--disable-slash-commands"]
        self.command += ["--effort", effort] if effort else []
        self.environment = {
            **os.environ,
            "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
            "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        }

    def ask(self, system: str, prompt: str) -> str:
        # Long texts go through files: command lines are short on Windows. The empty folder keeps
        # your own project out of the request.
        with tempfile.TemporaryDirectory(prefix="teacher-", ignore_cleanup_errors=True) as folder:
            (Path(folder) / "system.txt").write_text(system, encoding="utf-8")
            command = [*self.command, "--system-prompt-file", "system.txt"]
            try:
                done = subprocess.run(
                    command,
                    input=prompt.encode(),
                    capture_output=True,
                    cwd=folder,
                    env=self.environment,
                    timeout=self.timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired as error:
                raise Busy(f"claude gave no answer within {self.timeout:.0f} s") from error
        try:
            answer = json.loads(done.stdout)
        except ValueError:
            answer = {}
        if answer.get("is_error") is False and isinstance(answer.get("result"), str):
            return answer["result"]
        said = str(answer.get("result") or done.stderr.decode("utf-8", "replace") or "nothing")[
            :300
        ]
        if answer.get("api_error_status") in (408, 500, 502, 503, 504, 529) or not answer:
            raise Busy(f"claude said: {said}")
        raise TeacherError(f"claude said: {said}")


class Local:
    """A chat model from Hugging Face, one request at a time."""

    parallel = 1

    def __init__(self, name: str) -> None:
        self.name = name
        self._loaded: tuple[Any, Any] | None = None
        self._lock = threading.Lock()

    def ask(self, system: str, prompt: str) -> str:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        with self._lock:
            if self._loaded is None:
                path = self.name.removeprefix("hf/")
                device = "cuda" if torch.cuda.is_available() else "cpu"
                try:
                    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
                    self._loaded = (model.to(device).eval(), AutoTokenizer.from_pretrained(path))
                except (OSError, ValueError) as error:
                    raise TeacherError(f"cannot load {path}: {error}") from error
            model, tokenizer = self._loaded
            messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
            torch.manual_seed(0)
            output = model.generate(**inputs, max_new_tokens=2048, do_sample=True)
            return tokenizer.decode(
                output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )


class Desk:
    """Asks a teacher many things at once, keeps every answer on disk, and counts.

    The same question is never paid for twice, so a run that was stopped continues where it was.
    """

    def __init__(
        self,
        teacher: Teacher,
        cache: Path | None = None,
        budget: int = 1000,
        progress: Callable[[str], None] = lambda text: None,
    ) -> None:
        self.teacher = teacher
        self.budget = budget
        self.progress = progress
        self.asked = 0  # without the answers that were on disk already
        self._answered = 0
        self._lock = threading.Lock()
        self._db = sqlite3.connect(cache or ":memory:", check_same_thread=False, timeout=30)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS answers (question TEXT PRIMARY KEY, answer TEXT)"
        )

    def ask_all(self, questions: Sequence[tuple[str, str]]) -> list[str]:
        """Answers in the order of the (system, prompt) pairs."""
        with ThreadPoolExecutor(self.teacher.parallel) as pool:
            jobs = [pool.submit(self.ask, *question) for question in questions]
            try:
                return [job.result() for job in jobs]
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise

    def ask(self, system: str, prompt: str) -> str:
        key = hashlib.sha256("\0".join((self.teacher.name, system, prompt)).encode()).hexdigest()
        with self._lock:
            row = self._db.execute(
                "SELECT answer FROM answers WHERE question = ?", (key,)
            ).fetchone()
            if row is None and self.asked >= self.budget:
                raise TeacherError(
                    f"stopped after {self.asked} questions to {self.teacher.name} (--budget)"
                )
            self.asked += row is None
        answer = row[0] if row else self._insist(system, prompt)
        with self._lock, self._db:
            if row is None:
                self._db.execute("INSERT OR REPLACE INTO answers VALUES (?, ?)", (key, answer))
            self._answered += 1
            self.progress(f"{self._answered} answers from {self.teacher.name}")
        return answer

    def _insist(self, system: str, prompt: str) -> str:
        for attempt in range(ATTEMPTS):
            try:
                return self.teacher.ask(system, prompt)
            except Busy as error:
                if attempt == ATTEMPTS - 1:
                    raise TeacherError(f"gave up after {ATTEMPTS} attempts: {error}") from error
                time.sleep(2**attempt * (1 + random.random()))
        raise AssertionError

    def close(self) -> None:
        with contextlib.suppress(sqlite3.Error):
            self._db.close()
