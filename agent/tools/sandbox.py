import os

CONTAINER = "runspace-sandbox"
WORKSPACE = "/workspace"


def docker_exec(container: str, *command: str, interactive: bool = False) -> list[str]:
    flags = ["-i"] if interactive else []
    return ["docker", "exec", *flags, "-w", WORKSPACE, container, *command]


def docker_env() -> dict[str, str]:
    return {key: value for key, value in os.environ.items() if key != "OPENAI_API_KEY"}
