"""Local Ollama LLM adapter (Qwen2.5, etc.) using httpx with retries."""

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


class OllamaLLM:
    """Ollama REST API adapter for local open-weights models."""

    provider_name: str = "ollama"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5:7b",
        timeout: float = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
        max_attempts: int = 3,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter_fn: Callable[[float, float], float] = random.uniform,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.transport = transport
        self.max_attempts = max_attempts
        self.sleep_fn = sleep_fn
        self.jitter_fn = jitter_fn

    def _build_payload(self, system_prompt: str, user_prompt: str, stream: bool) -> dict[str, Any]:
        return {
            "model": self.model,
            "stream": stream,
            "options": {"temperature": 0.1},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        url = f"{self.base_url}/api/chat"

        async def _once() -> str:
            async with httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client:
                resp = await client.post(
                    url,
                    json=self._build_payload(system_prompt, user_prompt, stream=False),
                )
            if resp.status_code in RETRYABLE_STATUS_CODES:
                raise RetryableHTTPStatusError(
                    f"Ollama API error {resp.status_code}: {resp.text[:300]}",
                    status_code=resp.status_code,
                    retry_after=resp.headers.get("Retry-After"),
                )
            if resp.status_code >= 400:
                raise LLMError(
                    redact_secrets(f"Ollama API error {resp.status_code}: {resp.text[:300]}")
                )
            data = resp.json()
            return str(data.get("message", {}).get("content", "")).strip()

        return await run_with_retry(
            _once,
            provider=self.provider_name,
            max_attempts=self.max_attempts,
            sleep_fn=self.sleep_fn,
            jitter_fn=self.jitter_fn,
        )

    async def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
        url = f"{self.base_url}/api/chat"

        for attempt in range(self.max_attempts):
            yielded = False
            try:
                async with (
                    httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client,
                    client.stream(
                        "POST",
                        url,
                        json=self._build_payload(system_prompt, user_prompt, stream=True),
                    ) as resp,
                ):
                    if resp.status_code in RETRYABLE_STATUS_CODES:
                        body = (await resp.aread()).decode("utf-8", "replace")[:300]
                        raise RetryableHTTPStatusError(
                            f"Ollama stream error {resp.status_code}: {body}",
                            status_code=resp.status_code,
                            retry_after=resp.headers.get("Retry-After"),
                        )
                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode("utf-8", "replace")[:300]
                        raise LLMError(
                            redact_secrets(f"Ollama stream error {resp.status_code}: {body}")
                        )
                    async for line in resp.aiter_lines():
                        if not line.strip():
                            continue
                        payload = json.loads(line)
                        content = payload.get("message", {}).get("content")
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
                    raise LLMError(redact_secrets(f"Ollama stream request error: {exc}")) from exc
                delay = compute_backoff_delay(attempt, jitter_fn=self.jitter_fn)
                await self.sleep_fn(delay)
