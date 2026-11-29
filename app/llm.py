"""Thin Google Gemini REST client with function calling (no heavy SDK dependency)."""

from __future__ import annotations

import httpx

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class LLMError(RuntimeError):
    """Raised for any LLM failure; callers degrade to the rule-based policy."""


class GeminiClient:
    def __init__(self, http: httpx.AsyncClient, api_key: str, model: str):
        self._http = http
        self._api_key = api_key
        self._model = model

    async def generate(self, system: str, contents: list[dict], tools: list[dict]) -> dict:
        """Returns the first candidate's `content` ({role, parts})."""
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": contents,
            "tools": [{"functionDeclarations": tools}],
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": 2048,
                                 "thinkingConfig": {"thinkingLevel": "low"}},
            "safetySettings": [
                {"category": c, "threshold": "BLOCK_MEDIUM_AND_ABOVE"}
                for c in ("HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH",
                          "HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_DANGEROUS_CONTENT")
            ],
        }
        try:
            resp = await self._http.post(
                GEMINI_URL.format(model=self._model),
                json=body,
                # Key goes in a header, never the URL, so it cannot leak into access logs.
                headers={"x-goog-api-key": self._api_key},
            )
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPStatusError as exc:
            # Only the status code: the exception text may echo request details.
            raise LLMError(f"Gemini request failed (HTTP {exc.response.status_code})") from None
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMError(f"Gemini request failed ({type(exc).__name__})") from None
        candidates = data.get("candidates") or []
        content = candidates[0].get("content") if candidates else None
        if not content or not content.get("parts"):
            raise LLMError("Gemini returned no content")
        return content
