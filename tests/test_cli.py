import asyncio
import json
from contextlib import asynccontextmanager
from datetime import datetime
from types import SimpleNamespace

import httpx

from agent.agent import Tool
from agent.cli import chat, main


def test_chat_keeps_history_in_session_and_clears_it_in_next_session(monkeypatch, capsys):
    prompts = iter(["first", "second", "/exit", "new", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(prompts))

    async def complete(messages, _tools):
        users = [message["content"] for message in messages if message["role"] == "user"]
        return {"role": "assistant", "content": " + ".join(users)}

    asyncio.run(chat(complete, []))
    assert capsys.readouterr().out.splitlines() == ["Agent: first", "Agent: first + second"]
    asyncio.run(chat(complete, []))
    assert capsys.readouterr().out.splitlines() == ["Agent: new"]


def test_windows_chat_logs_messages_and_tool_results_in_order(tmp_path, monkeypatch):
    key = "test-provider-key"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.setenv("OPENAI_API_KEY", key)
    prompts = iter([f"Run {key}", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(prompts))

    def read_log():
        [path] = (tmp_path / "logs").glob("*.jsonl")
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    async def complete(_provider, messages, _tools):
        if messages[-1]["role"] == "user":
            return {
                "role": "assistant", "content": None, "reasoning_content": "private reasoning",
                "tool_calls": [
                    {"id": "one", "function": {
                        "name": "example", "arguments": json.dumps({"value": key}),
                    }},
                    {"id": "two", "function": {"name": "example", "arguments": "{}"}},
                ],
            }
        return {"role": "assistant", "content": "Finished", "reasoning_content": "private reasoning"}

    async def example(value=None):
        assert read_log()[-1]["event"] == "tool_call"
        if value is None:
            raise RuntimeError("unavailable")
        return {"nested": [{"output": f"echoed {value}"}], "exit_code": 0}

    @asynccontextmanager
    async def connect(_container):
        yield [Tool("example", "", {}, example)]

    monkeypatch.setattr("agent.cli.OpenAIProvider.complete", complete)
    monkeypatch.setattr("agent.cli.connect_browser", connect)
    asyncio.run(main())

    events = read_log()
    assert [entry["event"] for entry in events] == [
        "user_message", "tool_call", "tool_result", "tool_call", "tool_result", "agent_message",
    ]
    assert events[0]["content"] == "Run [REDACTED]"
    assert events[1]["name"] == "example"
    assert events[1]["arguments"] == {"value": "[REDACTED]"}
    assert events[1]["call_id"] == events[2]["call_id"] == "one"
    assert events[2]["result"] == {"nested": [{"output": "echoed [REDACTED]"}], "exit_code": 0}
    assert events[4]["result"] == {"error": "example failed (RuntimeError)."}
    assert events[4]["duration_ms"] >= 0
    assert events[5]["content"] == "Finished"
    assert all(datetime.fromisoformat(event["timestamp"]).tzinfo for event in events)
    assert key not in str(events)
    assert "private reasoning" not in str(events)


def test_chat_logs_request_and_session_token_usage(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_MODEL", "openrouter/free")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    prompts = iter(["Unavailable", "Use a tool", "No counts", "Bad counts", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(prompts))

    def reply(usage, **message):
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": "Done", **message}}],
            **({"usage": usage} if usage is not None else {}),
        })

    responses = iter([
        httpx.Response(429),
        reply({"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}, content=None, tool_calls=[
            {"id": "check", "type": "function", "function": {"name": "example", "arguments": "{}"}},
        ]),
        reply({"prompt_tokens": 40, "completion_tokens": 3, "total_tokens": 43}),
        reply(None),
        reply({"prompt_tokens": 1, "completion_tokens": True, "total_tokens": 2}),
    ])

    def respond(request):
        assert all("usage" not in message for message in json.loads(request.content)["messages"])
        return next(responses)

    async def example():
        return {"ok": True}

    @asynccontextmanager
    async def connect(_container):
        yield [Tool("example", "", {}, example)]

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr("agent.cli.httpx", SimpleNamespace(AsyncClient=lambda **_: client))
    monkeypatch.setattr("agent.cli.connect_browser", connect)
    asyncio.run(main())

    [path] = (tmp_path / "logs").glob("*.jsonl")
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    usage = [event for event in events if event["event"] == "token_usage"]
    assert [event["request_usage"] for event in usage] == [
        None,
        {"input_tokens": 12, "output_tokens": 5, "total_tokens": 17},
        {"input_tokens": 40, "output_tokens": 3, "total_tokens": 43},
        None,
        None,
    ]
    assert usage[0]["session_usage"] is None
    assert usage[1]["session_usage"] == {"input_tokens": 12, "output_tokens": 5, "total_tokens": 17}
    assert usage[-1]["session_usage"] == {"input_tokens": 52, "output_tokens": 8, "total_tokens": 60}
    assert [event["missing_requests"] for event in usage] == [1, 1, 1, 2, 3]
    [tool_call] = [event for event in events if event["event"] == "tool_call"]
    assert events.index(usage[1]) < events.index(tool_call) < events.index(usage[2])
