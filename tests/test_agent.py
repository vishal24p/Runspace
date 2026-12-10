import asyncio
import json

import pytest

from agent.agent import Agent, Tool, ToolCancelled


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


def test_interrupted_tool_batch_keeps_valid_history_for_completed_work():
    completed = []
    calls = [
        call("first", "record", '{"value":"done"}'),
        call("second", "interrupt", "{}"),
        call("third", "not_run", "{}"),
    ]

    async def record(value):
        completed.append(value)
        return {"recorded": value}

    async def interrupt():
        raise asyncio.CancelledError

    async def complete(messages, _tools):
        if messages[-1]["content"] == "Start batch":
            return {"role": "assistant", "content": None, "tool_calls": calls}
        assert messages[-6:-1] == [
            {"role": "user", "content": "Start batch"},
            {"role": "assistant", "content": None, "tool_calls": calls},
            {"role": "tool", "tool_call_id": "first", "content": '{"recorded": "done"}'},
            {"role": "tool", "tool_call_id": "second", "content": '{"error": "Tool batch interrupted; outcome unknown."}'},
            {"role": "tool", "tool_call_id": "third", "content": '{"error": "Tool was not run because the batch was interrupted."}'},
        ]
        return {"role": "assistant", "content": "Resumed safely"}

    async def verify():
        agent = Agent(complete, [
            Tool("record", "", {}, record),
            Tool("interrupt", "", {}, interrupt),
            Tool("not_run", "", {}, interrupt),
        ])
        with pytest.raises(asyncio.CancelledError):
            await agent.ask("Start batch")
        assert completed == ["done"]
        assert await agent.ask("Continue") == "Resumed safely"

    asyncio.run(verify())


def test_tool_turns_are_bounded_and_history_stays_valid():
    from agent.agent import MAX_TOOL_TURNS

    completions = 0
    executions = 0

    async def work():
        nonlocal executions
        executions += 1
        return {"ok": True}

    async def complete(messages, _tools):
        nonlocal completions
        completions += 1
        return {"role": "assistant", "content": None, "tool_calls": [call(str(completions), "work", "{}") ]}

    async def verify():
        agent = Agent(complete, [Tool("work", "", {}, work)])
        result = await agent.ask("Keep going")
        assert result == f"Stopped after reaching the {MAX_TOOL_TURNS} tool-turn limit."
        assert completions == executions == MAX_TOOL_TURNS
        assert [message["role"] for message in agent.messages].count("tool") == MAX_TOOL_TURNS

    asyncio.run(verify())


def test_cancelled_tool_preserves_command_id_and_stops_the_batch():
    provider_calls = 0
    command_calls = 0
    skipped_calls = 0

    async def terminal():
        nonlocal command_calls
        command_calls += 1
        raise ToolCancelled({"command_id": "abc123", "status": "running", "running": True})

    async def skipped():
        nonlocal skipped_calls
        skipped_calls += 1
        return {"unexpected": True}

    async def complete(_messages, _tools):
        nonlocal provider_calls
        provider_calls += 1
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [call("active", "terminal", "{}"), call("pending", "skipped", "{}")],
        }

    async def verify():
        agent = Agent(complete, [Tool("terminal", "", {}, terminal), Tool("skipped", "", {}, skipped)])
        with pytest.raises(ToolCancelled):
            await agent.ask("Run a long command")

        assert provider_calls == command_calls == 1
        assert skipped_calls == 0
        assert json.loads(agent.messages[-2]["content"]) == {
            "command_id": "abc123", "status": "running", "running": True,
        }
        assert agent.messages[-1]["tool_call_id"] == "pending"

    asyncio.run(verify())


def call(identifier, name, arguments):
    return {
        "id": identifier,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }
