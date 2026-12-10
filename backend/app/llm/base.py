"""Provider-agnostic LLM interface."""

from collections.abc import AsyncIterator
from typing import Protocol


class LLMError(RuntimeError):
    """Raised when an upstream LLM provider fails or is misconfigured."""


class BaseLLM(Protocol):
    """Abstract interface implemented by all CampusGPT LLM adapters."""

    provider_name: str
    model: str

    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Return a complete text completion."""
        ...

    def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
        """Yield incremental text chunks from the model."""
        ...
