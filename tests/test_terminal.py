import asyncio
import subprocess

import pytest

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
