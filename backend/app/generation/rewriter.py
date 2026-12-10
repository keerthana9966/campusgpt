"""Conversation memory (last N turns) and standalone query rewriting."""

from collections import defaultdict
from pathlib import Path

from app.core.logging import get_logger
from app.llm.base import BaseLLM
from app.llm.retry import redact_secrets
from app.schemas.qa import ChatTurn

logger = get_logger("app.generation.rewriter")

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "core" / "prompts"


class ConversationMemory:
    """Bounded in-memory conversation store keeping the last N turns per session."""

    def __init__(self, max_turns: int = 3) -> None:
        self.max_turns = max_turns
        self._sessions: dict[str, list[ChatTurn]] = defaultdict(list)

    def get_history(self, session_id: str) -> list[ChatTurn]:
        """Return up to the last `max_turns` user/assistant exchanges (2 * max_turns messages)."""
        if self.max_turns <= 0:
            return []
        return list(self._sessions.get(session_id, [])[-(self.max_turns * 2) :])

    def append_turn(self, session_id: str, question: str, answer: str) -> None:
        """Record a user question and assistant answer, trimming older turns."""
        if self.max_turns <= 0:
            return
        history = self._sessions[session_id]
        history.append(ChatTurn(role="user", content=question))
        history.append(ChatTurn(role="assistant", content=answer))
        max_messages = self.max_turns * 2
        if len(history) > max_messages:
            self._sessions[session_id] = history[-max_messages:]

    def clear(self, session_id: str) -> None:
        """Clear stored turns for a session."""
        self._sessions.pop(session_id, None)


class QueryRewriter:
    """Rewrites follow-up questions into standalone retrieval queries using recent turns."""

    def __init__(self, llm: BaseLLM, max_turns: int = 3) -> None:
        self.llm = llm
        self.max_turns = max_turns
        self.prompt_template = (_PROMPTS_DIR / "rewrite_v1.txt").read_text(encoding="utf-8").strip()

    async def rewrite(self, question: str, history: list[ChatTurn]) -> str:
        """Return standalone query; skips LLM call if there is no prior conversation."""
        if not history or self.max_turns <= 0:
            return question

        recent = history[-(self.max_turns * 2) :]
        formatted_history = "\n".join(
            f"{turn.role.capitalize()}: {turn.content}" for turn in recent
        )
        prompt = self.prompt_template.format(history=formatted_history, question=question)
        try:
            rewritten = await self.llm.generate(
                "Rewrite follow-up queries into standalone search queries.",
                prompt,
            )
        except Exception as exc:
            logger.warning(
                "query_rewrite_failed_using_original",
                extra={"extra_fields": {"error": redact_secrets(str(exc))}},
            )
            return question
        cleaned = rewritten.strip().strip('"').strip("'")
        return cleaned or question
