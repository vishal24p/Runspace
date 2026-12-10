import asyncio
import mimetypes
import re
from base64 import b64decode
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta
from functools import partial
from shutil import which

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent.agent import JsonObject, Tool
from agent.tools.sandbox import WORKSPACE, docker_env, docker_exec


async def _call_tool(session: ClientSession, name: str, container: str, /, **arguments: object) -> JsonObject:
    result = await session.call_tool(name, arguments=arguments)
    text, files, links = [], [], []
    for item in result.content:
        if item.type == "text":
            text.append(item.text)
        elif item.type in {"image", "audio"}:
            files.append(await _save_file(container, item.data, item.mimeType))
        elif item.type == "resource_link":
            links.append(str(item.uri))
        elif item.type == "resource":
            resource = item.resource
            if hasattr(resource, "text"):
                text.append(resource.text)
            else:
                files.append(await _save_file(container, resource.blob, resource.mimeType))
    output = {"error": text or ["Browser action failed."]} if result.isError else {}
    if text and not result.isError:
        output["text"] = text
    if files:
        output["files"] = files
    if links:
        output["links"] = links
    if result.structuredContent is not None:
        output["result"] = result.structuredContent
    return output


async def _save_file(container: str, data: str, mime_type: str | None) -> str:
    content = b64decode(data, validate=True)
    suffix = mimetypes.guess_extension(mime_type or "") or ".bin"
    script = (
        "import os, shutil, sys, tempfile\n"
        "with tempfile.NamedTemporaryFile(dir=os.getcwd(), prefix='obscura-', "
        "suffix=sys.argv[1], delete=False) as file:\n"
        "    shutil.copyfileobj(sys.stdin.buffer, file)\n"
        "print(file.name)\n"
    )
    process = await asyncio.create_subprocess_exec(
        *docker_exec(container, "python", "-c", script, suffix, interactive=True),
        env=docker_env(),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    stdout, _ = await process.communicate(content)
    path = stdout.decode("utf-8").strip()
    if process.returncode or not path.startswith(f"{WORKSPACE}/obscura-"):
        raise RuntimeError("Could not save browser capture in Docker.")
    return path


async def browser_tools(session: ClientSession, container: str) -> list[Tool]:
    tools = []
    names = {"terminal"}
    cursor = None
    while True:
        result = await session.list_tools(cursor=cursor)
        for item in result.tools:
            base_name = re.sub(r"[^a-zA-Z0-9_-]", "_", item.name)[:64] or "browser_tool"
            name = base_name
            suffix = 1
            while name in names:
                suffix += 1
                serial = f"_{suffix}"
                name = base_name[:64 - len(serial)] + serial
            names.add(name)
            tools.append(Tool(
                name, item.description or "", item.inputSchema,
                partial(_call_tool, session, item.name, container),
            ))
        cursor = result.nextCursor
        if cursor is None:
            return tools


@asynccontextmanager
async def connect_browser(container: str) -> AsyncIterator[list[Tool]]:
    binary = which("docker")
    if not binary:
        raise RuntimeError("Docker is missing from PATH. Start Docker Desktop before opening chat.")
    args = docker_exec(container, "obscura", "mcp", interactive=True)[1:]
    params = StdioServerParameters(command=binary, args=args, env=docker_env())
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=60)) as session:
            await session.initialize()
            tools = await browser_tools(session, container)
            if not any(tool.name == "browser_navigate" for tool in tools):
                raise RuntimeError("Obscura did not expose browser navigation.")
            yield tools
