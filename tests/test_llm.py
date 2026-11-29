import asyncio

import httpx
import pytest

from app.llm import GeminiClient, LLMError


def client_with(handler):
    return GeminiClient(httpx.AsyncClient(transport=httpx.MockTransport(handler)), "test-key", "test-model")


def test_key_sent_in_header_not_url():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["key"] = request.headers.get("x-goog-api-key")
        return httpx.Response(200, json={"candidates": [{"content": {"role": "model", "parts": [{"text": "hi"}]}}]})

    content = asyncio.run(client_with(handler).generate("sys", [], []))
    assert content["parts"][0]["text"] == "hi"
    assert seen["key"] == "test-key"
    assert "test-key" not in seen["url"]
    assert "test-model:generateContent" in seen["url"]


@pytest.mark.parametrize("response", [
    httpx.Response(500, json={"error": "boom"}),
    httpx.Response(200, json={"candidates": []}),
    httpx.Response(200, content=b"not json"),
])
def test_failures_raise_llm_error_without_leaking_key(response):
    with pytest.raises(LLMError) as exc:
        asyncio.run(client_with(lambda r: response).generate("sys", [], []))
    assert "test-key" not in str(exc.value)
