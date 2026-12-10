# Docker Terminal Agent Implementation Plan

> **Execution:** Use subagent-driven development after user approval.

**Goal:** Run a Python terminal-chat agent and Obscura in one reusable Docker container, with source on Windows and task files inside the container.

**Architecture:** A terminal chat drives an agent loop, an OpenAI-compatible provider adapter, and separate terminal and browser tool modules. Obscura runs locally through its MCP stdio interface. Source is mounted read-only; the agent works in a separate container directory. Each chat starts with empty history.

**Tech stack:** Python, OpenAI-compatible chat-completions tool calling, Obscura MCP, Docker, pytest.

**Approved design:** Terminal chat; one container; unrestricted shell commands; environment-based provider configuration; no persistent chat history; task files stored in the reused container.

## Files

- `agent/agent.py`: message and tool-call loop.
- `agent/cli.py`: interactive terminal entry point.
- `agent/provider.py`: OpenAI-compatible provider configuration and requests.
- `agent/tools/terminal.py`: shell command execution in the container workspace.
- `agent/tools/browser.py`: Obscura MCP connection and tool exposure.
- `Dockerfile`, dependency manifest, and Docker ignore rules: build and runtime.
- `tests/`: behavior tests for each component and integration boundaries.
- `README.md`: Windows setup, start/restart, configuration, and limitations.

## Steps

1. **Terminal tool:** Write failing tests for file creation, shell execution, nonzero exit codes, and output. Implement minimal terminal tool; verify tests pass.
2. **Browser tool:** Write failing tests for MCP tool discovery, argument forwarding, results, and errors. Connect to the documented local Obscura MCP process; verify tests pass.
3. **Provider and agent:** Write failing tests for environment configuration, model response, multiple tool calls and errors, and follow-up tool results. Implement the provider and agent loop; verify tests pass.
4. **Terminal chat:** Write failing tests for task input, exit, and fresh session history. Implement CLI; verify tests pass.
5. **Docker and documentation:** Install Python dependencies and a verified Obscura release in one image. Mount Windows source read-only, set a separate working directory inside the container, and document creation and reuse without deleting it. Document API key, base URL, and model environment variables.
6. **Verification:** Run the complete test suite, build the image, and exercise container start, terminal file creation, Obscura navigation, and container restart persistence. Exercise a real provider only if credentials are available; otherwise report that limitation.

## Review focus

- Invalid or missing provider settings produce clear errors without exposing secrets.
- Tool errors return to the agent without silently claiming success.
- Multiple tool calls preserve their IDs and responses.
- Reusing a stopped container keeps work files while a new chat starts empty.
- Removing a container deletes its internal work files; source mount is read-only.
