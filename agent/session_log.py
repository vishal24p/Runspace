import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from agent.agent import JsonObject, LogEvent


def _redact(value: object, secret: str) -> object:
    if isinstance(value, str):
        return value.replace(secret, "[REDACTED]")
    if isinstance(value, dict):
        return {_redact(key, secret): _redact(item, secret) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact(item, secret) for item in value]
    return value


@contextmanager
def open_session_log(directory: Path, api_key: str) -> Iterator[LogEvent]:
    directory.mkdir(exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=directory, prefix="chat-", suffix=".jsonl", delete=False,
    ) as output:
        failed = False

        def write(event: str, details: JsonObject) -> None:
            nonlocal failed
            if failed:
                return
            fields = {key: _redact(value, api_key) for key, value in details.items()} if api_key else details
            record = {"timestamp": datetime.now(UTC).isoformat(), "event": event, **fields}
            try:
                output.write(json.dumps(record, ensure_ascii=True) + "\n")
                output.flush()
            except OSError:
                failed = True
                print("Could not write the chat log. Logging stopped for this session.", file=sys.stderr)

        yield write
