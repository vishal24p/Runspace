import asyncio
import subprocess
from base64 import b64encode
from pathlib import Path

from mcp import types

from agent.tools.browser import browser_tools, connect_browser


def test_browser_translates_mcp_tool_schema_and_preserves_results():
    class ObscuraSession:
        async def list_tools(self, *, cursor=None):
            assert cursor is None
            return types.ListToolsResult(
                tools=[types.Tool(name="browser_navigate", description="Open URL", inputSchema={
                    "type": "object", "properties": {"url": {"type": "string"}},
                    "required": ["url"],
                })],
            )

        async def call_tool(self, name, *, arguments):
            assert name == "browser_navigate"
            url = arguments["url"]
            if url == "https://example.test":
                return types.CallToolResult(content=[types.TextContent(type="text", text="Page title")])
            return types.CallToolResult(
                isError=True,
                content=[types.TextContent(type="text", text="Navigation failed")],
            )

    async def verify():
        [tool] = await browser_tools(ObscuraSession(), "unused")
        metadata = tool.definition()["function"]
        assert metadata["name"] == "browser_navigate"
        assert metadata["parameters"]["required"] == ["url"]
        assert await tool.execute(url="https://example.test") == {"text": ["Page title"]}
        assert await tool.execute(url="https://unavailable.test") == {"error": ["Navigation failed"]}

    asyncio.run(verify())


def test_obscura_navigates_and_saves_capture_in_docker(sandbox_container):
    async def verify():
        async with connect_browser(sandbox_container) as tools:
            browser = {tool.name: tool.execute for tool in tools}
            navigation = await browser["browser_navigate"](url="https://example.com")
            assert "error" not in navigation
            snapshot = await browser["browser_snapshot"]()
            assert "Example Domain" in str(snapshot)
            capture = await browser["browser_screenshot"]()
        artifact = capture["files"][0]
        assert artifact.startswith("/workspace/")
        assert subprocess.check_output(
            ["docker", "exec", sandbox_container, "cat", artifact],
        ).startswith(b"\x89PNG\r\n")

    asyncio.run(verify())


def test_discovery_keeps_paginated_tools_and_saves_image_results(sandbox_container, tmp_path, monkeypatch):
    image = b"\x89PNG\r\n"
    monkeypatch.chdir(tmp_path)

    class ObscuraSession:
        async def list_tools(self, *, cursor=None):
            if cursor is None:
                return types.ListToolsResult(
                    tools=[types.Tool(name="browser_screenshot", inputSchema={"type": "object"})],
                    nextCursor="next-page",
                )
            assert cursor == "next-page"
            return types.ListToolsResult(
                tools=[types.Tool(name="tool.with spaces", inputSchema={
                    "type": "object", "properties": {"name": {"type": "string"}},
                })],
            )

        async def call_tool(self, name, *, arguments):
            assert name == "tool.with spaces"
            assert arguments == {"name": "fixture"}
            return types.CallToolResult(content=[types.ImageContent(
                type="image", mimeType="image/png", data=b64encode(image).decode(),
            )])

    async def verify():
        tools = await browser_tools(ObscuraSession(), sandbox_container)
        assert [tool.name for tool in tools] == ["browser_screenshot", "tool_with_spaces"]
        result = await tools[1].execute(name="fixture")
        artifact = result["files"][0]
        assert artifact.startswith("/workspace/obscura-")
        assert artifact.endswith(".png")
        assert not (tmp_path / Path(artifact).name).exists()
        assert subprocess.check_output(["docker", "exec", sandbox_container, "cat", artifact]) == image

    asyncio.run(verify())
