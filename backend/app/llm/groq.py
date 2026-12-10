"""Groq (OpenAI-compatible) LLM adapter using httpx with retries and SSE streaming."""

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


class GroqLLM:
    """Groq API adapter for Llama models."""

    provider_name: str = "groq"

    def __init__(
        self,
        api_key: str,
        model: str = "llama-3.1-8b-instant",
        base_url: str = "https://api.groq.com/openai/v1",
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
        max_attempts: int = 3,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter_fn: Callable[[float, float], float] = random.uniform,
    ) -> None:
        if not api_key:
            raise LLMError("GROQ_API_KEY is required when LLM_PROVIDER=groq.")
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
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _build_payload(self, system_prompt: str, user_prompt: str, stream: bool) -> dict[str, Any]:
        return {
            "model": self.model,
            "temperature": 0.1,
            "stream": stream,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        url = f"{self.base_url}/chat/completions"

        async def _once() -> str:
            async with httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client:
                resp = await client.post(
                    url,
                    headers=self._headers(),
                    json=self._build_payload(system_prompt, user_prompt, stream=False),
                )
            if resp.status_code in RETRYABLE_STATUS_CODES:
                raise RetryableHTTPStatusError(
                    f"Groq API error {resp.status_code}: {resp.text[:300]}",
                    status_code=resp.status_code,
                    retry_after=resp.headers.get("Retry-After"),
                )
            if resp.status_code >= 400:
                raise LLMError(
                    redact_secrets(f"Groq API error {resp.status_code}: {resp.text[:300]}")
                )
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                raise LLMError("Groq API returned no choices.")
            return str(choices[0].get("message", {}).get("content", "")).strip()

        return await run_with_retry(
            _once,
            provider=self.provider_name,
            max_attempts=self.max_attempts,
            sleep_fn=self.sleep_fn,
            jitter_fn=self.jitter_fn,
        )

    async def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
        url = f"{self.base_url}/chat/completions"

        for attempt in range(self.max_attempts):
            yielded = False
            try:
                async with (
                    httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client,
                    client.stream(
                        "POST",
                        url,
                        headers=self._headers(),
                        json=self._build_payload(system_prompt, user_prompt, stream=True),
                    ) as resp,
                ):
                    if resp.status_code in RETRYABLE_STATUS_CODES:
                        body = (await resp.aread()).decode("utf-8", "replace")[:300]
                        raise RetryableHTTPStatusError(
                            f"Groq stream error {resp.status_code}: {body}",
                            status_code=resp.status_code,
                            retry_after=resp.headers.get("Retry-After"),
                        )
                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode("utf-8", "replace")[:300]
                        raise LLMError(
                            redact_secrets(f"Groq stream error {resp.status_code}: {body}")
                        )
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        raw = line[len("data:") :].strip()
                        if not raw or raw == "[DONE]":
                            continue
                        payload = json.loads(raw)
                        for choice in payload.get("choices") or []:
                            delta = choice.get("delta") or {}
                            content = delta.get("content")
                            if content:
                                yielded = True
                                yield str(content)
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
                    raise LLMError(redact_secrets(f"Groq stream request error: {exc}")) from exc
                delay = compute_backoff_delay(attempt, jitter_fn=self.jitter_fn)
                await self.sleep_fn(delay)
