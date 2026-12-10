import asyncio
import sys
from pathlib import Path

import httpx

from agent.agent import Agent, Complete, LogEvent, Tool
from agent.provider import OpenAIProvider, ProviderError, Settings
from agent.session_log import open_session_log
from agent.tools.browser import connect_browser
from agent.tools.sandbox import CONTAINER
from agent.tools.terminal import terminal_tool


async def chat(complete: Complete, tools: list[Tool], log: LogEvent | None = None) -> None:
    agent = Agent(complete, tools, log)
    while True:
        try:
            message = input("You: ").strip()
        except EOFError:
            return
        if message == "/exit":
            return
        if message:
            try:
                reply = await agent.ask(message)
            except ProviderError as error:
                if log is not None:
                    log("provider_error", {"error": str(error)})
                print(f"Provider error: {error}", file=sys.stderr)
            else:
                print(f"Agent: {reply}")


async def main() -> None:
    settings = Settings.from_env()
    async with httpx.AsyncClient(timeout=120) as client, connect_browser(CONTAINER) as browser:
        with open_session_log(Path("logs"), settings.api_key) as log:
            provider = OpenAIProvider(settings, client, log=log)
            await chat(provider.complete, [terminal_tool(CONTAINER), *browser], log)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print()
    except (ValueError, RuntimeError, OSError, ExceptionGroup) as error:
        print(f"Chat error: {error}", file=sys.stderr)
        sys.exit(1)
