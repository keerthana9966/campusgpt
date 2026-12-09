"""Groq (OpenAI-compatible) LLM adapter using httpx with SSE streaming."""

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.llm.base import LLMError


class GroqLLM:
    """Groq API adapter for Llama models."""

    def __init__(
        self,
        api_key: str,
        model: str = "llama-3.1-8b-instant",
        base_url: str = "https://api.groq.com/openai/v1",
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise LLMError("GROQ_API_KEY is required when LLM_PROVIDER=groq.")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.transport = transport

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
        async with httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client:
            resp = await client.post(
                url,
                headers=self._headers(),
                json=self._build_payload(system_prompt, user_prompt, stream=False),
            )
        if resp.status_code >= 400:
            raise LLMError(f"Groq API error {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise LLMError("Groq API returned no choices.")
        return str(choices[0].get("message", {}).get("content", "")).strip()

    async def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
        url = f"{self.base_url}/chat/completions"
        async with (
            httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client,
            client.stream(
                "POST",
                url,
                headers=self._headers(),
                json=self._build_payload(system_prompt, user_prompt, stream=True),
            ) as resp,
        ):
            if resp.status_code >= 400:
                body = await resp.aread()
                raise LLMError(
                    f"Groq stream error {resp.status_code}: {body.decode('utf-8', 'replace')[:300]}"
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
                        yield str(content)
