import json
import threading
import urllib.error
import urllib.request

import openai
import pytest

from tinycall.caller import Caller
from tinycall.server import LARGEST_BODY, make_server


@pytest.fixture(scope="module")
def address(caller):
    server = make_server(caller, "toy", "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


@pytest.fixture(scope="module")
def client(address):
    return openai.OpenAI(base_url=f"{address}/v1", api_key="unused", max_retries=0)


@pytest.fixture(scope="module")
def tools(caller):
    return [function.to_json() for function in caller.functions]


def ask(client, text, **options):
    messages = [{"role": "system", "content": "ignored"}, {"role": "user", "content": text}]
    return client.chat.completions.create(model="toy", messages=messages, **options)


def arguments(reply):
    (call,) = reply.choices[0].message.tool_calls
    return json.loads(call.function.arguments)


def test_a_call_comes_back_through_the_openai_client(client, tools):
    reply = ask(client, "turn off the kitchen light", tools=tools)
    (choice,) = reply.choices
    (call,) = choice.message.tool_calls
    assert choice.finish_reason == "tool_calls"
    assert (call.type, call.function.name) == ("function", "set_light")
    assert json.loads(call.function.arguments) == {"room": "kitchen", "on": False}
    assert 0 < reply.tinycall["confidence"] <= 1
    assert reply.usage.total_tokens > 5


def test_without_tools_the_model_uses_all_it_knows(client):
    assert arguments(ask(client, "play 周杰伦")) == {"music": "周杰伦"}


def test_no_call_is_said_in_words(client, tools):
    message = ask(client, "thanks", tools=tools).choices[0]
    assert message.finish_reason == "stop"
    assert message.message.tool_calls is None
    assert message.message.content == "None of my functions can do that."


def test_streaming(client, tools):
    chunks = list(ask(client, "hall light on", tools=tools, stream=True))
    (call,) = chunks[0].choices[0].delta.tool_calls
    assert json.loads(call.function.arguments) == {"room": "hall", "on": True}
    assert chunks[-1].choices[0].finish_reason == "tool_calls"


def test_the_client_limits_the_functions(client, tools):
    only_music = [tool for tool in tools if tool["function"]["name"] == "play"]
    reply = ask(client, "hall light on", tools=only_music, tool_choice="required")
    assert {c.function.name for c in reply.choices[0].message.tool_calls} == {"play"}
    named = {"type": "function", "function": {"name": "play"}}
    reply = ask(client, "hall light on", tools=tools, tool_choice=named)
    assert {c.function.name for c in reply.choices[0].message.tool_calls} == {"play"}
    reply = ask(client, "hall light on", tools=tools, tool_choice="none")
    assert reply.choices[0].message.tool_calls is None


def test_an_agent_loop_ends(client, tools):
    messages = [{"role": "user", "content": "turn off the kitchen light"}]
    reply = client.chat.completions.create(model="toy", messages=messages, tools=tools)
    message = reply.choices[0].message
    messages.append(message.model_dump(exclude_none=True))
    messages.append(
        {"role": "tool", "tool_call_id": message.tool_calls[0].id, "content": "kitchen is off"}
    )
    reply = client.chat.completions.create(model="toy", messages=messages, tools=tools)
    assert reply.choices[0].message.content == "kitchen is off"
    assert reply.choices[0].finish_reason == "stop"


def test_content_in_parts(client):
    parts = [{"type": "text", "text": "play"}, {"type": "text", "text": "Bach"}]
    assert arguments(ask(client, parts)) == {"music": "Bach"}


def test_models(client):
    assert [model.id for model in client.models.list()] == ["toy"]


def other_tool(name, **properties):
    parameters = {"type": "object", "properties": properties}
    return {"type": "function", "function": {"name": name, "parameters": parameters}}


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"tools": [other_tool("fly")]}, "not trained on 'fly'. It knows set_light, play"),
        ({"tools": [other_tool("play", song={})]}, "play has other arguments than in the training"),
        ({"tool_choice": {"type": "function", "function": {"name": "x"}}}, "tool_choice names 'x'"),
        ({"messages": []}, "messages has to be a list"),
        ({"messages": [{"role": "assistant", "content": "hi"}]}, "has to be from the user"),
        ({"messages": [{"role": "user", "content": None}]}, "the last message has no text"),
        ({"messages": [{"role": "user", "content": " "}]}, "the request is empty"),
        ({"messages": [{"role": "user", "content": "a" * 1001}]}, "can have 1000 characters"),
    ],
)
def test_mistakes_of_the_client(client, options, message):
    default = {"model": "toy", "messages": [{"role": "user", "content": "play Bach"}]}
    with pytest.raises(openai.BadRequestError) as error:
        client.chat.completions.create(**{**default, **options})
    assert message in error.value.body["message"]


@pytest.mark.parametrize(
    ("path", "body", "headers", "status"),
    [
        ("/v1/chat/completions", b"{", {}, 400),
        ("/v1/chat/completions", b"[]", {}, 400),
        ("/v1/chat/completions", b"{}", {"Content-Length": str(LARGEST_BODY + 1)}, 400),
        ("/v1/embeddings", b"{}", {}, 404),
        ("/", None, {}, 404),
    ],
)
def test_strange_requests_get_an_error_and_not_a_crash(address, path, body, headers, status):
    request = urllib.request.Request(address + path, body, headers)
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(request, timeout=10)
    assert error.value.code == status
    assert json.load(error.value)["error"]["message"]


def test_doubt_and_missing_arguments_become_questions(caller):
    from tinycall.server import answer

    body = {"messages": [{"role": "user", "content": "hall light on"}]}
    careful = Caller(
        caller._run.model, caller.grammar._tokenizer, caller.functions, min_confidence=1.01
    )
    message, reason, _ = answer(careful, body)
    assert reason == "stop"
    assert message["content"] == 'I am not sure. Did you mean set_light(room="hall", on=True)?'

    careful.fallback = lambda request: [type(caller("play Bach")[0])("set_light", {"room": ...})]
    message, _, extra = answer(careful, body)
    assert message["content"] == "Please tell me more: set_light needs room."
    assert extra["missing"] == {"set_light": ["room"]}


def test_many_clients_at_once(client):
    found = {}

    def one(name):
        reply = ask(client, f"play {name}")
        found[name] = json.loads(reply.choices[0].message.tool_calls[0].function.arguments)["music"]

    names = ["Queen", "Abba", "Blur", "Oasis", "Bach"] * 4
    threads = [threading.Thread(target=one, args=(name,)) for name in names]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert found == {name: name for name in names}
