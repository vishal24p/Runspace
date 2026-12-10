import asyncio
from agent.agent import Tool
from agent.tools.sandbox import docker_env, docker_exec

OUTPUT_LIMIT = 16_384


async def _read_output(stream: asyncio.StreamReader) -> str:
    captured = bytearray()
    while chunk := await stream.read(8192):
        captured.extend(chunk[:OUTPUT_LIMIT + 1 - len(captured)])
    output = captured[:OUTPUT_LIMIT].decode("utf-8", errors="replace")
    if len(captured) > OUTPUT_LIMIT:
        output += "\n[output truncated]"
    return output


async def run_command(command: str, container: str) -> dict[str, str | int]:
    if not isinstance(command, str) or not command.strip():
        raise ValueError("A nonempty shell command is required.")
    process = await asyncio.create_subprocess_exec(
        *docker_exec(container, "sh", "-c", command),
        env=docker_env(),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await asyncio.gather(_read_output(process.stdout), _read_output(process.stderr))
    return {"exit_code": await process.wait(), "stdout": stdout, "stderr": stderr}


def terminal_tool(container: str) -> Tool:
    async def execute(command: str) -> dict[str, str | int]:
        return await run_command(command, container)

    return Tool(
        "terminal",
        "Run a Linux shell command in the container workspace. Returns exit code, stdout and stderr.",
        {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
            "additionalProperties": False,
        },
        execute,
    )
