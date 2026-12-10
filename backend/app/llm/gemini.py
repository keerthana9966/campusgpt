"""Google Gemini REST adapter using httpx with retries and SSE streaming support."""

import asyncio
import json
import random
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import httpx

from app.llm.base import LLMError
from app.llm.retry import (
    RETRYABLE_STATUS_CODES,
    RetryableHTTPStatusError,
    compute_backoff_delay,
    redact_secrets,
    run_with_retry,
)


class GeminiLLM:
    """Gemini API adapter (free tier via Google AI Studio)."""

    provider_name: str = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
        max_attempts: int = 3,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter_fn: Callable[[float, float], float] = random.uniform,
    ) -> None:
        if not api_key:
            raise LLMError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini.")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.transport = transport
        self.max_attempts = max_attempts
        self.sleep_fn = sleep_fn
        self.jitter_fn = jitter_fn

    def _headers(self) -> dict[str, str]:
        return {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }

    def _build_payload(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        return {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.1},
        }

    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        url = f"{self.base_url}/models/{self.model}:generateContent"

        async def _once() -> str:
            async with httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client:
                resp = await client.post(
                    url,
                    headers=self._headers(),
                    json=self._build_payload(system_prompt, user_prompt),
                )
            if resp.status_code in RETRYABLE_STATUS_CODES:
                raise RetryableHTTPStatusError(
                    f"Gemini API error {resp.status_code}: {resp.text[:300]}",
                    status_code=resp.status_code,
                    retry_after=resp.headers.get("Retry-After"),
                )
            if resp.status_code >= 400:
                raise LLMError(
                    redact_secrets(f"Gemini API error {resp.status_code}: {resp.text[:300]}")
                )
            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                raise LLMError("Gemini API returned no candidates.")
            parts = candidates[0].get("content", {}).get("parts") or []
            return "".join(str(p.get("text", "")) for p in parts).strip()

        return await run_with_retry(
            _once,
            provider=self.provider_name,
            max_attempts=self.max_attempts,
            sleep_fn=self.sleep_fn,
            jitter_fn=self.jitter_fn,
        )

    async def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
        url = f"{self.base_url}/models/{self.model}:streamGenerateContent"

        for attempt in range(self.max_attempts):
            yielded = False
            try:
                async with (
                    httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client,
                    client.stream(
                        "POST",
                        url,
                        headers=self._headers(),
                        params={"alt": "sse"},
                        json=self._build_payload(system_prompt, user_prompt),
                    ) as resp,
                ):
                    if resp.status_code in RETRYABLE_STATUS_CODES:
                        body = (await resp.aread()).decode("utf-8", "replace")[:300]
                        raise RetryableHTTPStatusError(
                            f"Gemini stream error {resp.status_code}: {body}",
                            status_code=resp.status_code,
                            retry_after=resp.headers.get("Retry-After"),
                        )
                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode("utf-8", "replace")[:300]
                        raise LLMError(
                            redact_secrets(f"Gemini stream error {resp.status_code}: {body}")
                        )
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        raw = line[len("data:") :].strip()
                        if not raw or raw == "[DONE]":
                            continue
                        payload = json.loads(raw)
                        for cand in payload.get("candidates") or []:
                            for part in cand.get("content", {}).get("parts") or []:
                                text = str(part.get("text", ""))
                                if text:
                                    yielded = True
                                    yield text
                return
            except RetryableHTTPStatusError as exc:
                if yielded or attempt >= self.max_attempts - 1:
                    raise
                delay = compute_backoff_delay(
                    attempt, retry_after=exc.retry_after, jitter_fn=self.jitter_fn
                )
                await self.sleep_fn(delay)
            except httpx.RequestError as exc:
                if yielded or attempt >= self.max_attempts - 1:
                    raise LLMError(redact_secrets(f"Gemini stream request error: {exc}")) from exc
                delay = compute_backoff_delay(attempt, jitter_fn=self.jitter_fn)
                await self.sleep_fn(delay)
