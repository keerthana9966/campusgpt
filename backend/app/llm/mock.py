"""Deterministic mock LLM adapter for offline unit and integration tests."""

import re
from collections.abc import AsyncIterator

_CHUNK_HEADER_RE = re.compile(r"\[(\d+)\]\s+([^\n]+)\n(.*?)(?=\n\[\d+\]|\Z)", re.DOTALL)


class MockLLM:
    """Offline mock LLM that extracts grounded sentences with valid [n] citations."""

    def __init__(
        self,
        canned_response: str | None = None,
        model: str = "mock-rag-v1",
        provider_name: str = "mock",
    ) -> None:
        self.provider_name = provider_name
        self.model = model
        self.canned_response = canned_response
        self.calls: list[tuple[str, str]] = []

    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        if self.canned_response is not None:
            return self.canned_response

        # If used as a query rewriter, return the follow-up question cleanly
        if "<follow_up_question>" in user_prompt:
            match = re.search(
                r"<follow_up_question>\s*(.*?)\s*</follow_up_question>", user_prompt, re.DOTALL
            )
            return match.group(1).strip() if match else user_prompt.strip()

        # Extract the first retrieved chunk and ground the answer in it with [1]
        matches = _CHUNK_HEADER_RE.findall(user_prompt)
        if not matches:
            return "I couldn't find this in the provided documents."
        idx, _meta, body = matches[0]
        lines = [
            ln.strip()
            for ln in body.strip().splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        first_sentence = lines[0] if lines else body.strip().splitlines()[0].strip()
        if not first_sentence:
            return "I couldn't find this in the provided documents."
        return f"{first_sentence} [{idx}]"

    async def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
        text = await self.generate(system_prompt, user_prompt)
        for token in text.split(" "):
            yield token + " "
