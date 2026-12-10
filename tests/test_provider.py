import asyncio
import json

import httpx
import pytest

from agent.provider import OpenAIProvider, ProviderError, Settings


def test_provider_reads_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    monkeypatch.setenv("OPENAI_MODEL", "fixture-model")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    settings = Settings.from_env()
    assert settings.model == "fixture-model"
    assert settings.base_url == "https://api.openai.com/v1"
    assert "fixture-key" not in repr(settings)


def test_invalid_base_url_does_not_expose_credentials(monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "fixture-model")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://user:secret@example.test/v1")
    with pytest.raises(ValueError, match="OPENAI_BASE_URL") as error:
        Settings.from_env()
    assert "secret" not in str(error.value)


def test_openai_endpoint_requires_key(monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "fixture-model")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        Settings.from_env()


def test_provider_uses_configured_endpoint_and_forwards_tools():
    schema = {"type": "function", "function": {"name": "terminal"}}

    def respond(request):
        assert str(request.url) == "https://local.test/api/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer fixture-key"
        assert json.loads(request.content) == {
            "model": "fixture-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "tools": [schema],
        }
        message = {"role": "assistant", "content": "Hello back"}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    async def complete():
        settings = Settings("fixture-model", "https://local.test/api/v1", "fixture-key")
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            provider = OpenAIProvider(settings, client)
            return await provider.complete([{"role": "user", "content": "Hello"}], [schema])

    assert asyncio.run(complete())["content"] == "Hello back"


def test_provider_errors_do_not_echo_response_body():
    async def complete():
        transport = httpx.MockTransport(lambda request: httpx.Response(401, text="secret"))
        async with httpx.AsyncClient(transport=transport) as client:
            provider = OpenAIProvider(Settings("test", "http://local.test/v1", ""), client)
            await provider.complete([], [])

    with pytest.raises(ProviderError, match="HTTP 401") as error:
        asyncio.run(complete())
    assert "secret" not in str(error.value)
