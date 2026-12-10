import asyncio
import re
import time
import uuid

from agent.agent import Tool, ToolCancelled
from agent.tools.sandbox import WORKSPACE, docker_env

OUTPUT_LIMIT = 16_384
COMMAND_CHECK_SECONDS = 30
STOP_GRACE_SECONDS = 5
MAX_WAIT_SECONDS = 300
COMMAND_DIR = "/tmp/runspace-terminal"
COMMAND_RUNNER = r'''import ctypes
import os
import signal
import subprocess
import sys
import threading
import time

base, command = sys.argv[1:3]
pid = os.getpid()
# PR_SET_CHILD_SUBREAPER keeps orphaned command descendants under this supervisor.
if ctypes.CDLL(None).prctl(36, 1, 0, 0, 0):
    sys.exit(125)
open(base + ".started", "w").close()
process = subprocess.Popen(["sh", "-c", command], stdout=subprocess.PIPE, stderr=subprocess.PIPE)

def capture(stream, path):
    size = 0
    with open(path, "wb", buffering=0) as output:
        while chunk := os.read(stream.fileno(), 8192):
            if size < 16385:
                kept = chunk[:16385 - size]
                output.write(kept)
                size += len(kept)

def descendants():
    parents = {}
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        try:
            stat = open(entry.path + "/stat").read()
            parents[int(entry.name)] = int(stat[stat.rfind(")") + 2:].split()[1])
        except (OSError, ValueError):
            pass
    found = {pid}
    changed = True
    while changed:
        changed = False
        for child, parent in parents.items():
            if parent in found and child not in found:
                found.add(child)
                changed = True
    return found - {pid}, parents

readers = [
    threading.Thread(target=capture, args=(process.stdout, base + ".stdout")),
    threading.Thread(target=capture, args=(process.stderr, base + ".stderr")),
]
for reader in readers:
    reader.start()

current_signal = None
while True:
    try:
        request = open(base + ".request").read().strip()
        os.unlink(base + ".request")
    except FileNotFoundError:
        request = ""
    if request in {"term", "kill"}:
        open(base + ".stopped", "w").close()
        try:
            os.unlink(base + ".stop_error")
        except FileNotFoundError:
            pass
        current_signal = signal.SIGTERM if request == "term" else signal.SIGKILL
    if current_signal is not None:
        children, parents = descendants()
        direct_children = [child for child in children if parents.get(child) == pid]
        for child in direct_children:
            try:
                pidfd = os.pidfd_open(child)
            except ProcessLookupError:
                continue
            except OSError as error:
                open(base + ".stop_error", "w").write(str(error))
                current_signal = None
                break
            try:
                signal.pidfd_send_signal(pidfd, current_signal)
            except ProcessLookupError:
                pass
            except OSError as error:
                open(base + ".stop_error", "w").write(str(error))
                current_signal = None
                break
            finally:
                os.close(pidfd)
    status = process.poll()
    children, parents = descendants()
    for child in children:
        if parents.get(child) == pid and child != process.pid:
            try:
                os.waitpid(child, os.WNOHANG)
            except ChildProcessError:
                pass
    if status is not None and not children:
        break
    time.sleep(0.1)

for reader in readers:
    reader.join()
sys.exit(status if status >= 0 else 128 - status)
'''


async def _read_output(stream: asyncio.StreamReader) -> str:
    captured = bytearray()
    while chunk := await stream.read(8192):
        captured.extend(chunk[:OUTPUT_LIMIT + 1 - len(captured)])
    output = captured[:OUTPUT_LIMIT].decode("utf-8", errors="replace")
    if len(captured) > OUTPUT_LIMIT:
        output += "\n[output truncated]"
    return output


async def _docker_call(container: str, *command: str, detached: bool = False) -> dict[str, str | int]:
    args = ["docker", "exec"]
    if detached:
        args.append("-d")
    args.extend(["-w", WORKSPACE, container, *command])
    process = await asyncio.create_subprocess_exec(
        *args,
        env=docker_env(),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await asyncio.gather(
        _read_output(process.stdout), _read_output(process.stderr),
    )
    return {"exit_code": await process.wait(), "stdout": stdout, "stderr": stderr}


def _base(command_id: str) -> str:
    if not isinstance(command_id, str) or not re.fullmatch(r"[0-9a-f]{32}", command_id):
        raise ValueError("Invalid command ID.")
    return f"{COMMAND_DIR}/{command_id}"


async def _read_file(container: str, path: str) -> str | None:
    result = await _docker_call(
        container, "sh", "-c",
        'if [ -f "$1" ]; then tail -c 16385 "$1"; else exit 44; fi', "_", path,
    )
    if result["exit_code"] == 44:
        return None
    if result["exit_code"]:
        raise RuntimeError("Could not inspect the command in the container.")
    return str(result["stdout"])


async def command_status(command_id: str, container: str) -> dict[str, str | int | bool]:
    try:
        base = _base(command_id)
        started = await _read_file(container, f"{base}.started")
        if started is None:
            return {"command_id": command_id, "status": "error", "running": False,
                    "error": "Unknown or expired command ID."}
        stdout = await _read_file(container, f"{base}.stdout") or ""
        stderr = await _read_file(container, f"{base}.stderr") or ""
        exit_code = await _read_file(container, f"{base}.exit")
        stopped = await _read_file(container, f"{base}.stopped") is not None
        stop_error = await _read_file(container, f"{base}.stop_error")
    except (TypeError, ValueError) as error:
        return {"status": "error", "running": False, "error": str(error)}
    except RuntimeError as error:
        return {"command_id": command_id, "status": "error", "running": False, "error": str(error)}

    result: dict[str, str | int | bool] = {
        "command_id": command_id,
        "status": "running",
        "running": True,
        "stdout": stdout,
        "stderr": stderr,
    }
    if exit_code is None:
        result["status"] = "stop_failed" if stop_error else "running"
        if stop_error:
            result["error"] = stop_error
        return result
    try:
        result["exit_code"] = int(exit_code.strip())
        result.update(status="stopped" if stopped else "completed", running=False, stopped=stopped)
    except ValueError:
        result["status"] = "error"
        result["running"] = False
        result["error"] = "Command returned an invalid exit code."
    return result


async def run_command(
    command: str,
    container: str,
    check_after_seconds: int | None = None,
) -> dict[str, str | int | bool]:
    if not isinstance(command, str) or not command.strip():
        raise ValueError("A nonempty shell command is required.")

    command_id = uuid.uuid4().hex
    script = (
        f'mkdir -p "{COMMAND_DIR}"; base="{COMMAND_DIR}/$1"; '
        ': > "$base.stdout"; : > "$base.stderr"; '
        'rm -f "$base.started" "$base.exit" "$base.stopped" "$base.stop_error" "$base.request"; '
        'setsid python -c "$2" "$base" "$3"; status=$?; '
        'printf "%s\\n" "$status" > "$base.exit"'
    )
    status: dict[str, str | int | bool] | None = None
    try:
        started = await _docker_call(
            container, "sh", "-c", script, "_", command_id, COMMAND_RUNNER, command, detached=True,
        )
        if started["exit_code"]:
            return {"error": f"Could not start command ({started['stderr']})."}

        deadline = time.monotonic() + 1
        status = await command_status(command_id, container)
        while status.get("status") in {"error", "starting"} and time.monotonic() < deadline:
            if status.get("status") == "error" and status.get("error") != "Unknown or expired command ID.":
                return status
            await asyncio.sleep(0.05)
            status = await command_status(command_id, container)
        if status.get("status") != "running":
            return status
        deadline = time.monotonic() + (
            COMMAND_CHECK_SECONDS if check_after_seconds is None else check_after_seconds
        )
        while status.get("running") and time.monotonic() < deadline:
            await asyncio.sleep(min(0.25, max(0, deadline - time.monotonic())))
            status = await command_status(command_id, container)
        return status
    except asyncio.CancelledError:
        result: dict[str, str | int | bool] = status.copy() if status is not None else {
            "command_id": command_id,
            "status": "starting",
            "running": True,
            "stdout": "",
            "stderr": "",
        }
        result["command_id"] = command_id
        result["message"] = "Command may still be running. Use this ID with action=status to inspect it."
        raise ToolCancelled(result) from None


async def wait_command(command_id: str, container: str, seconds: int) -> dict[str, str | int | bool]:
    if type(seconds) is not int or not 1 <= seconds <= MAX_WAIT_SECONDS:
        return {"error": f"Wait must be between 1 and {MAX_WAIT_SECONDS} seconds."}
    status = await command_status(command_id, container)
    if status["running"]:
        deadline = time.monotonic() + seconds
        while status.get("running") and time.monotonic() < deadline:
            await asyncio.sleep(min(0.25, max(0, deadline - time.monotonic())))
            status = await command_status(command_id, container)
    return status


async def _write_request(base: str, container: str, request: str) -> bool:
    result = await _docker_call(
        container,
        "sh", "-c",
        'tmp="$1.request.$2.tmp"; printf "%s\\n" "$2" > "$tmp" && mv -f "$tmp" "$1.request"',
        "_", base, request,
    )
    return result["exit_code"] == 0


async def stop_command(command_id: str, container: str) -> dict[str, str | int | bool]:
    status = await command_status(command_id, container)
    if not status["running"]:
        return status
    if status["status"] == "stop_failed":
        return status

    try:
        base = _base(command_id)
        written = await _write_request(base, container, "term")
    except (TypeError, ValueError, RuntimeError) as error:
        return {**status, "error": str(error)}
    if not written:
        return {**status, "error": "Could not request command termination."}
    status = await command_status(command_id, container)
    if not status["running"]:
        return status
    if status["status"] == "stop_failed":
        return status

    deadline = time.monotonic() + STOP_GRACE_SECONDS
    while time.monotonic() < deadline:
        await asyncio.sleep(min(0.2, max(0, deadline - time.monotonic())))
        status = await command_status(command_id, container)
        if not status["running"]:
            return status
        if status["status"] == "stop_failed":
            return status

    try:
        written = await _write_request(base, container, "kill")
    except RuntimeError as error:
        return {**status, "error": str(error)}
    if not written:
        return {**status, "error": "Could not request command termination."}
    status = await command_status(command_id, container)
    if not status["running"]:
        return status

    deadline = time.monotonic() + STOP_GRACE_SECONDS
    while time.monotonic() < deadline:
        await asyncio.sleep(min(0.2, max(0, deadline - time.monotonic())))
        status = await command_status(command_id, container)
        if not status["running"]:
            return status
        if status["status"] == "stop_failed":
            return status
    return {**status, "status": "stop_failed", "running": True,
            "error": "Command is still running after the stop request."}


def terminal_tool(container: str) -> Tool:
    async def execute(
        action: str = "run",
        command: str | None = None,
        command_id: str | None = None,
        seconds: int = COMMAND_CHECK_SECONDS,
    ) -> dict[str, str | int | bool]:
        if action == "run":
            if command is None:
                return {"error": "A command is required for action=run."}
            return await run_command(command, container)
        if command_id is None:
            return {"error": f"A command_id is required for action={action}."}
        if action not in {"status", "wait", "stop"}:
            return {"error": "Action must be run, status, wait, or stop."}
        if action == "status":
            return await command_status(command_id, container)
        if action == "wait":
            return await wait_command(command_id, container, seconds)
        return await stop_command(command_id, container)

    return Tool(
        "terminal",
        "Run a shell command or manage a running command. Run returns after completion or a 30-second check. "
        "For a running result, use status to inspect output, wait to wait longer, or stop to terminate it.",
        {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["run", "status", "wait", "stop"]},
                "command": {"type": "string"},
                "command_id": {"type": "string"},
                "seconds": {"type": "integer", "minimum": 1, "maximum": MAX_WAIT_SECONDS},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
        execute,
    )
