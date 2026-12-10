# Runspace agent

The agent and its model-provider connection run on Windows. Terminal commands and the [Obscura browser](https://www.obscura.sh/) run inside a Docker workspace. Provider credentials stay on Windows.

## Start on Windows

Open PowerShell in this folder with uv and Docker Desktop running in Linux container mode. Edit `.env` to set `OPENAI_MODEL`, `OPENAI_API_KEY`, and `OPENAI_BASE_URL` for your provider. Use a model that supports Chat Completions tool calling.

```powershell
docker build -t runspace-sandbox .
docker run -d --init --name runspace-sandbox runspace-sandbox
uv run --locked --env-file .env python -m agent.cli
```

Type a task, for example: “Open https://example.com and save the page title to title.txt.” Type `/exit` to end the chat. Start another chat with the same `uv run` command; chat history starts fresh.

## Long commands

Terminal commands return when they finish. If a command is still running after 30 seconds, the agent receives its command ID and current output. It can inspect progress with `status`, wait 1–300 seconds with `wait`, or stop the command with `stop`. Stop sends `SIGTERM`, waits up to five seconds, then sends `SIGKILL` and confirms the command and its descendants exited. Each user message is limited to 20 tool-call rounds.

## Chat logs

Each chat writes a JSON Lines file in `logs/` on Windows. It records your messages, visible agent replies, and tool calls with their IDs, arguments, results, errors, timestamps, and duration. Terminal results include stdout, stderr, and exit code as returned by the tool. Browser captures stay in Docker and appear as paths in the log.

Each model request also writes a `token_usage` event with the provider's input, output, and total token counts in `request_usage`, and a running total in `session_usage`. This includes requests that trigger tools and follow-up requests that read tool results. If counts are unavailable, `request_usage` is `null` and `missing_requests` increases. The session total sums only reported counts and stays `null` until the first report.

Git ignores `logs/`. The log omits model reasoning and masks the configured provider API key. Prompts, tool arguments, and output can still contain private data or other credentials. Review the file before sharing it.

## Workspace and container

Agent-created files, including browser captures, stay in `/workspace` inside the container. Restart a stopped container with `docker start runspace-sandbox`. Removing the container deletes its files. To back them up before removal:

```powershell
docker cp runspace-sandbox:/workspace/. .\runspace-backup
```

The sandbox receives no provider credentials or host-folder mounts by default. Its unrestricted shell can change or delete its files, use the network, and return data to the model provider. Treat tasks and web content as untrusted inputs.

## Project layout

- `agent/cli.py`: Windows terminal chat
- `agent/agent.py`: model and tool loop
- `agent/provider.py`: OpenAI-compatible provider
- `agent/tools/`: Docker terminal and Obscura MCP

Run tests with `uv run --locked python -m pytest`. To include Docker integration tests, first build the image and set `$env:RUNSPACE_TEST_IMAGE = 'runspace-sandbox'`.
