"""A server that speaks the protocol of OpenAI: POST /v1/chat/completions with tools.

It answers with calls and never runs a function. That is the job of the client.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from tinycall.caller import Answer, Caller

LARGEST_BODY = 10_000_000
NOTHING = "None of my functions can do that."


class BadRequest(ValueError):
    """The client asked for something that this server cannot do."""


def make_server(caller: Caller, name: str, host: str, port: int) -> ThreadingHTTPServer:
    class BoundHandler(Handler):
        pass

    BoundHandler.caller, BoundHandler.name = caller, name
    return ThreadingHTTPServer((host, port), BoundHandler)


class Handler(BaseHTTPRequestHandler):
    caller: Caller
    name: str
    protocol_version = "HTTP/1.1"
    timeout = 60  # seconds that a silent client may keep a thread

    def do_GET(self) -> None:
        if self.path.rstrip("/") == "/v1/models":
            model = {"id": self.name, "object": "model", "created": 0, "owned_by": "tinycall"}
            self.reply(200, {"object": "list", "data": [model]})
        else:
            self.fail(404, f"there is nothing at {self.path}")

    def do_POST(self) -> None:
        try:
            body = self.read_body()
            if self.path.rstrip("/") != "/v1/chat/completions":
                self.fail(404, f"there is nothing at {self.path}")
                return
            message, reason, extra = answer(self.caller, body)
        except BadRequest as error:
            self.fail(400, str(error))
            return
        shell = {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "created": int(time.time()),
            "model": self.name,
            "tinycall": extra,
        }
        if not body.get("stream"):
            usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": extra["tokens"]}
            choice = {"index": 0, "message": message, "finish_reason": reason, "logprobs": None}
            full = {**shell, "object": "chat.completion", "choices": [choice], "usage": usage}
            self.reply(200, full)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        for event in stream(shell, message, reason):
            self.wfile.write(f"data: {event}\n\n".encode())
        self.close_connection = True

    def read_body(self) -> dict[str, Any]:
        size = self.headers.get("Content-Length", "")
        if not size.isdigit() or int(size) > LARGEST_BODY:
            self.close_connection = True  # what is left in the pipe is not another request
            raise BadRequest("the request needs a Content-Length below 10 MB")
        try:
            body = json.loads(self.rfile.read(int(size)))
        except ValueError as error:
            raise BadRequest(f"the body is not valid JSON: {error}") from error
        if not isinstance(body, dict):
            raise BadRequest("the body has to be a JSON object")
        return body

    def reply(self, status: int, content: dict[str, Any]) -> None:
        data = json.dumps(content, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def fail(self, status: int, message: str) -> None:
        error = {"message": message, "type": "invalid_request_error", "param": None, "code": None}
        self.reply(status, {"error": error})

    def log_message(self, format: str, *args: Any) -> None:
        """Requests are private. They do not belong in a log."""


def answer(caller: Caller, body: dict[str, Any]) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """The message for the client, why it ends, and what only tinycall can say about it."""
    role, text = last_message(body.get("messages"))
    if role == "tool":
        # The client ran the call and asks for a closing word. The result is the best one we have.
        message = {"role": "assistant", "content": text or "Done."}
        return message, "stop", {"tokens": 0}
    only, must_call = allowed(caller, body)
    try:
        found = caller(text, only, must_call)
    except ValueError as error:
        raise BadRequest(str(error)) from error
    extra = {
        "confidence": round(found.confidence, 4),
        "milliseconds": round(found.milliseconds, 1),
        "tokens": found.tokens,
    }
    if missing := {call.name: call.missing for call in found if call.missing}:
        extra["missing"] = missing
    if found and found.sure and not missing:
        calls = [
            {
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(call.arguments, ensure_ascii=False),
                },
            }
            for call in found
        ]
        return {"role": "assistant", "content": None, "tool_calls": calls}, "tool_calls", extra
    return {"role": "assistant", "content": in_words(found)}, "stop", extra


def in_words(found: Answer) -> str:
    """What to say if there is no call to make."""
    if not found:
        return NOTHING
    if not found.sure:
        return f"I am not sure. Did you mean {found}?"
    needs = [f"{call.name} needs {', '.join(call.missing)}" for call in found if call.missing]
    return f"Please tell me more: {'; '.join(needs)}."


def last_message(messages: Any) -> tuple[str, str]:
    """Role and text of the last message. Every request is on its own, earlier ones do not count."""
    if not isinstance(messages, list) or not messages or not isinstance(messages[-1], dict):
        raise BadRequest("messages has to be a list with at least one message")
    role, content = messages[-1].get("role"), messages[-1].get("content")
    if role not in ("user", "tool"):
        raise BadRequest("the last message has to be from the user")
    if isinstance(content, list):
        content = " ".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    if not isinstance(content, str):
        raise BadRequest("the last message has no text")
    return role, content


def allowed(caller: Caller, body: dict[str, Any]) -> tuple[list[str] | None, bool]:
    """Which functions the client permits, and whether it insists on a call."""
    known = {function.name: function for function in caller.functions}
    names = None
    if body.get("tools"):
        try:
            tools = [tool["function"] for tool in body["tools"]]
            names = [tool["name"] for tool in tools]
        except (TypeError, KeyError) as error:
            raise BadRequest("a tool needs a function with a name") from error
        for tool in tools:
            if tool["name"] not in known:
                raise BadRequest(
                    f"this model was not trained on {tool['name']!r}. It knows {', '.join(known)}"
                )
            asked = set((tool.get("parameters") or {}).get("properties") or {})
            trained = {param.name for param in known[tool["name"]].params}
            if asked != trained:
                raise BadRequest(
                    f"{tool['name']} has other arguments than in the training: "
                    f"{', '.join(sorted(asked ^ trained))}"
                )
    choice = body.get("tool_choice")
    if choice == "none":
        return [], False
    if isinstance(choice, dict):
        name = (choice.get("function") or {}).get("name")
        if name not in (known if names is None else names):
            raise BadRequest(f"tool_choice names {name!r}, which is not among the tools")
        return [name], True
    return names, choice == "required"


def stream(shell: dict[str, Any], message: dict[str, Any], reason: str) -> Iterator[str]:
    """The same answer as server-sent events. It is short, so it comes in one piece."""
    delta = dict(message)
    if "tool_calls" in delta:
        delta["tool_calls"] = [{"index": n, **c} for n, c in enumerate(delta["tool_calls"])]
    for part, finish in ((delta, None), ({}, reason)):
        choice = {"index": 0, "delta": part, "finish_reason": finish, "logprobs": None}
        chunk = {**shell, "object": "chat.completion.chunk", "choices": [choice]}
        yield json.dumps(chunk, ensure_ascii=False)
    yield "[DONE]"
