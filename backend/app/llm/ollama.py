"""Local Ollama LLM adapter (Qwen2.5, etc.) using httpx."""

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.llm.base import LLMError


class OllamaLLM:
    """Ollama REST API adapter for local open-weights models."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5:7b",
        timeout: float = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.transport = transport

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
        async with httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client:
            resp = await client.post(
                url,
                json=self._build_payload(system_prompt, user_prompt, stream=False),
            )
        if resp.status_code >= 400:
            raise LLMError(f"Ollama API error {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        return str(data.get("message", {}).get("content", "")).strip()

    async def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
        url = f"{self.base_url}/api/chat"
        async with (
            httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client,
            client.stream(
                "POST",
                url,
                json=self._build_payload(system_prompt, user_prompt, stream=True),
            ) as resp,
        ):
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", "replace")[:300]
                raise LLMError(f"Ollama stream error {resp.status_code}: {body}")
            async for line in resp.aiter_lines():
                if not line.strip():
                    continue
                payload = json.loads(line)
                content = payload.get("message", {}).get("content")
                if content:
                    yield str(content)
