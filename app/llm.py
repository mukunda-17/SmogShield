"""Thin Google Gemini REST client with function calling (no heavy SDK dependency)."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

JSON = dict[str, Any]

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
MAX_ATTEMPTS = 2
RETRY_STATUS = {429, 500, 502, 503, 504}
RETRY_DELAY_SECONDS = 0.8


class LLMError(RuntimeError):
    """Raised for any LLM failure; callers degrade to the rule-based policy."""


class GeminiClient:
    """Minimal async client for Gemini `generateContent` with function declarations."""

    def __init__(self, http: httpx.AsyncClient, api_key: str, model: str) -> None:
        """Use a shared HTTP client; the key is only ever sent as a header."""
        self._http = http
        self._api_key = api_key
        self._model = model

    async def generate(self, system: str, contents: list[JSON], tools: list[JSON]) -> JSON:
        """Return the first candidate's `content` ({role, parts}).

        Raises:
            LLMError: on any HTTP, timeout or parsing failure (the message never contains the key).
        """
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": contents,
            "tools": [{"functionDeclarations": tools}],
            "generationConfig": {
                "temperature": 0.3,
                "maxOutputTokens": 2048,
                "thinkingConfig": {"thinkingLevel": "low"},
            },
            "safetySettings": [
                {"category": c, "threshold": "BLOCK_MEDIUM_AND_ABOVE"}
                for c in (
                    "HARM_CATEGORY_HARASSMENT",
                    "HARM_CATEGORY_HATE_SPEECH",
                    "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                    "HARM_CATEGORY_DANGEROUS_CONTENT",
                )
            ],
        }
        data = await self._post_with_retry(body)
        candidates = data.get("candidates") or []
        content: JSON | None = candidates[0].get("content") if candidates else None
        if not content or not content.get("parts"):
            raise LLMError("Gemini returned no content")
        return content

    async def _post_with_retry(self, body: JSON) -> JSON:
        """One quick retry for transient overload (429/5xx, timeouts); anything else fails fast."""
        for attempt in range(MAX_ATTEMPTS):
            try:
                resp = await self._http.post(
                    GEMINI_URL.format(model=self._model),
                    json=body,
                    # Key goes in a header, never the URL, so it cannot leak into access logs.
                    headers={"x-goog-api-key": self._api_key},
                )
                resp.raise_for_status()
                data: JSON = resp.json()
                return data
            except httpx.HTTPStatusError as exc:
                code = exc.response.status_code
                if code in RETRY_STATUS and attempt + 1 < MAX_ATTEMPTS:
                    await asyncio.sleep(RETRY_DELAY_SECONDS)
                    continue
                # Only the status code: the exception text may echo request details.
                raise LLMError(f"Gemini request failed (HTTP {code})") from None
            except httpx.TimeoutException:
                if attempt + 1 < MAX_ATTEMPTS:
                    continue
                raise LLMError("Gemini request timed out") from None
            except (httpx.HTTPError, ValueError) as exc:
                raise LLMError(f"Gemini request failed ({type(exc).__name__})") from None
        raise LLMError("Gemini request failed")  # pragma: no cover
