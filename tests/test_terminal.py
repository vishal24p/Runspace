import asyncio
import subprocess

import pytest

from agent.agent import ToolCancelled
from agent.tools import terminal
from agent.tools.terminal import run_command, terminal_tool


def test_shell_creates_file_in_workspace(sandbox_container, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = asyncio.run(run_command("printf 'hello\n' > note.txt && pwd", sandbox_container))
    contents = subprocess.check_output(
        ["docker", "exec", sandbox_container, "cat", "/workspace/note.txt"], text=True,
    )
    assert contents == "hello\n"
    assert not (tmp_path / "note.txt").exists()
    assert result["stdout"].strip() == "/workspace"
    assert result["exit_code"] == 0


def test_shell_reports_stderr_and_exit_code(sandbox_container):
    result = asyncio.run(run_command("echo failed >&2; exit 7", sandbox_container))
    assert result["exit_code"] == 7
    assert result["stderr"].strip() == "failed"


def test_large_output_is_truncated_without_stopping_command(sandbox_container):
    command = "python -c \"print('x' * 100000); open('finished', 'w').close()\""
    result = asyncio.run(run_command(command, sandbox_container))
    assert asyncio.run(run_command("test -f finished", sandbox_container))["exit_code"] == 0
    assert len(result["stdout"]) < 100000
    assert result["stdout"].endswith("[output truncated]")


def test_provider_key_is_not_inherited_by_shell(sandbox_container, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "credential")
    result = asyncio.run(run_command('test -z "${OPENAI_API_KEY+x}"', sandbox_container))
    assert result["exit_code"] == 0


def test_model_cannot_override_terminal_container():
    tool = terminal_tool("runspace-sandbox")
    with pytest.raises(TypeError, match="container"):
        tool.execute(command="pwd", container="another-container").close()


def test_long_command_stays_running_and_supports_status_wait_and_stop(monkeypatch):
    state = {"running": True, "stdout": "progress", "stderr": "", "exit_code": "", "stopped": False}
    requests = []

    async def docker_call(_container, *command, detached=False):
        if detached:
            assert "setsid" in command[2]
            return {"exit_code": 0, "stdout": "", "stderr": ""}
        if command[0] == "sh" and "tail -c" in command[2]:
            path = command[-1]
            if path.endswith(".started"):
                output = "started"
            elif path.endswith(".stdout"):
                output = state["stdout"]
            elif path.endswith(".stderr"):
                output = state["stderr"]
            elif path.endswith(".stopped"):
                output = "stopped" if state["stopped"] else ""
            else:
                output = state["exit_code"]
            exit_code = 44 if path.endswith(".exit") and not output else 0
            return {"exit_code": exit_code, "stdout": output, "stderr": ""}
        if command[0] == "sh" and ".request" in command[2]:
            request = command[-1]
            requests.append(request)
            state["stopped"] = True
            if request == "kill":
                state.update(running=False, exit_code="137")
        return {"exit_code": 0, "stdout": "", "stderr": ""}

    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr(terminal, "_docker_call", docker_call)
    monkeypatch.setattr(terminal, "COMMAND_CHECK_SECONDS", 0)
    monkeypatch.setattr(terminal, "STOP_GRACE_SECONDS", 0)
    monkeypatch.setattr(terminal.asyncio, "sleep", no_sleep)
    async def verify():
        tool = terminal_tool("runspace-sandbox")
        running = await tool.execute(action="run", command="echo progress")
        assert running["status"] == "running", running
        assert running["stdout"] == "progress"
        assert state["running"]

        status = await tool.execute(action="status", command_id=running["command_id"])
        assert status["running"]

        waited = await tool.execute(action="wait", command_id=running["command_id"], seconds=1)
        assert waited["running"]

        stopped = await tool.execute(action="stop", command_id=running["command_id"])
        assert stopped["status"] == "stopped", stopped
        assert stopped["exit_code"] == 137
        assert requests == ["term", "kill"]

    asyncio.run(verify())


def test_terminal_requires_a_valid_command_id_for_management_actions(monkeypatch):
    tool = terminal_tool("runspace-sandbox")

    async def missing_file(_container, *_command, **_kwargs):
        return {"exit_code": 44, "stdout": "", "stderr": ""}

    monkeypatch.setattr(terminal, "_docker_call", missing_file)

    async def verify():
        missing = await tool.execute(action="status")
        invalid = await tool.execute(action="status", command_id="../bad")
        unknown = await tool.execute(action="status", command_id="0" * 32)
        assert "required" in missing["error"]
        assert invalid["error"] == "Invalid command ID."
        assert unknown["error"] == "Unknown or expired command ID."

    asyncio.run(verify())


def test_cancellation_after_launch_returns_command_id(monkeypatch):
    async def started(*_args, **_kwargs):
        return {"exit_code": 0, "stdout": "", "stderr": ""}

    async def running(returned_id, _container):
        return {
            "command_id": returned_id,
            "status": "running",
            "running": True,
            "stdout": "partial",
            "stderr": "",
        }

    async def cancel(_seconds):
        raise asyncio.CancelledError

    monkeypatch.setattr(terminal, "_docker_call", started)
    monkeypatch.setattr(terminal, "command_status", running)
    monkeypatch.setattr(terminal.asyncio, "sleep", cancel)

    async def verify():
        with pytest.raises(ToolCancelled) as error:
            await terminal.run_command("sleep 30", "runspace-sandbox")
        assert len(error.value.result["command_id"]) == 32
        assert error.value.result["running"]
        assert "action=status" in error.value.result["message"]

    asyncio.run(verify())


def test_stop_does_not_claim_completion_if_supervisor_does_not_exit(monkeypatch):
    requests = []

    async def running(command_id, _container):
        return {
            "command_id": command_id,
            "status": "running",
            "running": True,
            "stdout": "",
            "stderr": "",
        }

    async def docker_call(_container, *command, **_kwargs):
        if command[0] == "sh" and ".request" in command[2]:
            requests.append(command[-1])
        return {"exit_code": 0, "stdout": "", "stderr": ""}

    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr(terminal, "command_status", running)
    monkeypatch.setattr(terminal, "_docker_call", docker_call)
    monkeypatch.setattr(terminal, "STOP_GRACE_SECONDS", 0)
    monkeypatch.setattr(terminal.asyncio, "sleep", no_sleep)

    async def verify():
        result = await terminal.stop_command("a" * 32, "runspace-sandbox")
        assert result["status"] == "stop_failed"
        assert result["running"]
        assert requests == ["term", "kill"]

    asyncio.run(verify())


def test_stop_requests_are_written_atomically(monkeypatch):
    async def docker_call(_container, *command, **_kwargs):
        assert "request.$2.tmp" in command[2]
        assert "mv -f" in command[2]
        assert command[-1] == "term"
        return {"exit_code": 0, "stdout": "", "stderr": ""}

    monkeypatch.setattr(terminal, "_docker_call", docker_call)

    async def verify():
        assert await terminal._write_request("/tmp/session", "container", "term")

    asyncio.run(verify())


def test_completed_command_uses_its_saved_exit_code(monkeypatch):
    async def read_file(_container, path):
        if path.endswith(".started"):
            return "started"
        if path.endswith(".exit"):
            return "0\n"
        if path.endswith(".stopped"):
            return None
        return ""

    monkeypatch.setattr(terminal, "_read_file", read_file)

    async def verify():
        status = await terminal.command_status("a" * 32, "runspace-sandbox")
        assert status["status"] == "completed"
        assert status["exit_code"] == 0

    asyncio.run(verify())


def test_fast_command_returns_before_long_check_interval(sandbox_container, monkeypatch):
    monkeypatch.setattr(terminal, "COMMAND_CHECK_SECONDS", 30)
    result = asyncio.run(run_command("printf fast", sandbox_container))
    assert result["status"] == "completed"
    assert result["stdout"] == "fast"
    assert result["exit_code"] == 0


def test_long_command_can_be_inspected_and_stopped(sandbox_container, monkeypatch):
    monkeypatch.setattr(terminal, "COMMAND_CHECK_SECONDS", 1)
    tool = terminal_tool(sandbox_container)

    async def verify():
        running = await tool.execute(action="run", command="printf started; sleep 60 &")
        assert running["running"]
        assert running["stdout"] == "started"

        status = await tool.execute(action="status", command_id=running["command_id"])
        assert status["running"]
        assert status["stdout"] == "started"

        stopped = await tool.execute(action="stop", command_id=running["command_id"])
        assert stopped["status"] == "stopped"
        assert stopped["stopped"]

    asyncio.run(verify())


def test_stop_escalates_when_command_ignores_term(sandbox_container, monkeypatch):
    monkeypatch.setattr(terminal, "COMMAND_CHECK_SECONDS", 1)
    monkeypatch.setattr(terminal, "STOP_GRACE_SECONDS", 1)
    tool = terminal_tool(sandbox_container)

    async def verify():
        running = await tool.execute(action="run", command="trap '' TERM; sleep 60 & wait")
        assert running["running"]

        stopped = await tool.execute(action="stop", command_id=running["command_id"])
        assert stopped["status"] == "stopped"
        assert stopped["stopped"]
        assert stopped["exit_code"] == 137

    asyncio.run(verify())


def test_stop_handles_escaped_setsid_child_with_inherited_output(sandbox_container, monkeypatch):
    monkeypatch.setattr(terminal, "COMMAND_CHECK_SECONDS", 1)
    monkeypatch.setattr(terminal, "STOP_GRACE_SECONDS", 1)
    tool = terminal_tool(sandbox_container)

    async def verify():
        running = await tool.execute(action="run", command="setsid sh -c 'sleep 60' &")
        assert running["running"]

        status = await tool.execute(action="status", command_id=running["command_id"])
        assert status["running"]

        stopped = await tool.execute(action="stop", command_id=running["command_id"])
        assert stopped["status"] == "stopped"
        assert stopped["stopped"]

    asyncio.run(verify())
