import asyncio
import json

import pytest

from agent.agent import Agent, Tool


def test_agent_returns_each_result_to_its_original_tool_call():
    async def terminal(command):
        return {"stdout": command, "exit_code": 0}

    async def failing_tool():
        raise RuntimeError("unavailable")

    async def complete(messages, tools):
        assert [tool["function"]["name"] for tool in tools] == ["terminal", "browser"]
        if messages[-1]["role"] == "user":
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    call("first", "terminal", '{"command":"hello"}'),
                    call("second", "browser", "{}"),
                    call("third", "terminal", "garbage"),
                    call("fourth", "missing", "{}"),
                ],
            }
        results = messages[-4:]
        assert [result["tool_call_id"] for result in results] == ["first", "second", "third", "fourth"]
        assert json.loads(results[0]["content"]) == {"stdout": "hello", "exit_code": 0}
        assert "RuntimeError" in json.loads(results[1]["content"])["error"]
        assert "JSON object" in json.loads(results[2]["content"])["error"]
        assert "Unknown tool" in json.loads(results[3]["content"])["error"]
        return {"role": "assistant", "content": "Finished"}

    tools = [Tool("terminal", "", {}, terminal), Tool("browser", "", {}, failing_tool)]
    assert asyncio.run(Agent(complete, tools).ask("Run task")) == "Finished"


def test_failed_provider_turn_does_not_leave_broken_history():
    async def complete(messages, _tools):
        if messages[-1]["content"] == "first":
            raise RuntimeError("provider unavailable")
        assert [message["content"] for message in messages if message["role"] == "user"] == ["second"]
        return {"role": "assistant", "content": "recovered"}

    async def verify():
        agent = Agent(complete, [])
        with pytest.raises(RuntimeError, match="provider unavailable"):
            await agent.ask("first")
        assert await agent.ask("second") == "recovered"

    asyncio.run(verify())


def test_provider_failure_keeps_trace_of_completed_tool(tmp_path):
    file = tmp_path / "created.txt"
    tool_call = call("file-1", "write_file", "{}")

    async def write_file():
        with file.open("a") as output:
            output.write("hello\n")
        return {"path": file.name}

    async def complete(messages, _tools):
        latest = messages[-1]
        if latest["role"] == "tool":
            raise RuntimeError("provider unavailable after tool finished")
        if latest["content"] == "Write once":
            return {"role": "assistant", "content": None, "tool_calls": [tool_call]}
        assert messages[-4:-1] == [
            {"role": "user", "content": "Write once"},
            {"role": "assistant", "content": None, "tool_calls": [tool_call]},
            {"role": "tool", "tool_call_id": "file-1", "content": '{"path": "created.txt"}'},
        ]
        return {"role": "assistant", "content": "File was written"}

    async def verify():
        agent = Agent(complete, [Tool("write_file", "", {}, write_file)])
        with pytest.raises(RuntimeError, match="after tool finished"):
            await agent.ask("Write once")
        assert await agent.ask("What happened?") == "File was written"
        assert file.read_text() == "hello\n"

    asyncio.run(verify())


def call(identifier, name, arguments):
    return {
        "id": identifier,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }
