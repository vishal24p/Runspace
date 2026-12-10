import os
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import httpx

from agent.agent import JsonObject, LogEvent

DEFAULT_BASE_URL = "https://api.openai.com/v1"


class ProviderError(RuntimeError):
    pass


@dataclass(frozen=True)
class Settings:
    model: str
    base_url: str
    api_key: str = field(repr=False)

    @classmethod
    def from_env(cls) -> "Settings":
        model = os.getenv("OPENAI_MODEL", "").strip()
        if not model:
            raise ValueError("Set OPENAI_MODEL to a model that supports tool calling.")
        base_url = os.getenv("OPENAI_BASE_URL", DEFAULT_BASE_URL).strip().rstrip("/")
        try:
            url = urlsplit(base_url)
            _ = url.port
            valid_url = (
                url.scheme in {"http", "https"} and url.hostname
                and url.username is None and not (url.query or url.fragment)
                and not any(char.isspace() for char in base_url)
            )
        except ValueError:
            valid_url = False
        if not valid_url:
            raise ValueError("OPENAI_BASE_URL must be an HTTP(S) API base URL without credentials.")
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if url.hostname == "api.openai.com" and not api_key:
            raise ValueError("Set OPENAI_API_KEY to use the OpenAI API.")
        if api_key and not all(33 <= ord(char) <= 126 for char in api_key):
            raise ValueError("OPENAI_API_KEY contains invalid characters.")
        return cls(model, base_url, api_key)


class OpenAIProvider:
    def __init__(self, settings: Settings, client: httpx.AsyncClient, log: LogEvent | None = None) -> None:
        self.settings = settings
        self.client = client
        self.log = log
        self.session_usage: dict[str, int] | None = None
        self.missing_requests = 0

    def _record_usage(self, usage: object) -> None:
        if self.log is None:
            return

        request_usage = None
        if isinstance(usage, dict):
            counts = {
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
            }
            if all(type(value) is int and value >= 0 for value in counts.values()):
                request_usage = counts

        if request_usage is None:
            self.missing_requests += 1
        else:
            previous = self.session_usage or {}
            self.session_usage = {
                name: value + previous.get(name, 0) for name, value in request_usage.items()
            }

        self.log("token_usage", {
            "request_usage": request_usage,
            "session_usage": self.session_usage,
            "missing_requests": self.missing_requests,
        })

    async def complete(self, messages: list[JsonObject], tools: list[JsonObject]) -> JsonObject:
        settings = self.settings
        headers = {"Authorization": f"Bearer {settings.api_key}"} if settings.api_key else {}
        body = {"model": settings.model, "messages": messages}
        if tools:
            body["tools"] = tools
        usage = None
        try:
            response = await self.client.post(
                f"{settings.base_url}/chat/completions", headers=headers, json=body,
            )
            response.raise_for_status()
            payload = response.json()
            usage = payload.get("usage")
            message = payload["choices"][0]["message"]
            content = message.get("content")
            calls = message.get("tool_calls") or []
            if content is not None and not isinstance(content, str):
                raise TypeError
            if not isinstance(calls, list):
                raise TypeError
            for call in calls:
                if call["type"] != "function" or not all(isinstance(value, str) for value in (
                    call["id"], call["function"]["name"], call["function"]["arguments"],
                )):
                    raise TypeError
        except httpx.HTTPStatusError as error:
            raise ProviderError(f"Provider returned HTTP {error.response.status_code}.") from None
        except httpx.RequestError as error:
            raise ProviderError(f"Could not reach the provider ({type(error).__name__}).") from None
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            raise ProviderError("Provider returned an invalid chat completion.") from None
        finally:
            self._record_usage(usage)

        reply = {"role": "assistant", "content": content}
        if calls:
            reply["tool_calls"] = calls
        if isinstance(message.get("reasoning_content"), str):
            reply["reasoning_content"] = message["reasoning_content"]
        return reply
