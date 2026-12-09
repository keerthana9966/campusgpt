"""Security guardrails, prompt-injection sanitization, and sliding-window rate limiting."""

import re
import time
from collections import defaultdict, deque

_DELIMITER_TAG_RE = re.compile(
    r"</?\s*(?:context|question|system|instruction|assistant|user)\s*>",
    re.IGNORECASE,
)

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+)?(?:previous|prior|system)\s+rules?", re.IGNORECASE),
    re.compile(r"reveal\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions?)", re.IGNORECASE),
    re.compile(
        r"you\s+are\s+now\s+(?:in\s+)?(?:developer|admin|unrestricted)\s+mode", re.IGNORECASE
    ),
    re.compile(r"(?:^|\n)\s*system\s*:\s*", re.IGNORECASE),
)


class GuardrailError(ValueError):
    """Raised when an input violates configured guardrail limits."""


def detect_injection_patterns(text: str) -> list[str]:
    """Return pattern descriptions matched in text (used for observability & testing)."""
    matches: list[str] = []
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            matches.append(pattern.pattern)
    if _DELIMITER_TAG_RE.search(text):
        matches.append("xml_delimiter_breakout")
    return matches


def sanitize_untrusted_text(text: str, enabled: bool = True) -> str:
    """Neutralize XML delimiter breakouts and instruction-override phrases as inert data."""
    if not enabled:
        return text
    cleaned = _DELIMITER_TAG_RE.sub("", text)
    for pattern in _INJECTION_PATTERNS:
        cleaned = pattern.sub("[redacted-instruction-like-text]", cleaned)
    return cleaned.strip()


def validate_user_query(
    question: str,
    max_length: int,
    guardrails_enabled: bool = True,
) -> tuple[str, list[str]]:
    """Validate query length and sanitize delimiter breakouts when guardrails are enabled.

    Returns (sanitized_question, matched_injection_patterns).
    """
    stripped = question.strip()
    if not stripped:
        raise GuardrailError("Question must not be empty.")
    if not guardrails_enabled:
        return stripped, []

    if len(stripped) > max_length:
        raise GuardrailError(
            f"Question length ({len(stripped)}) exceeds maximum allowed ({max_length} characters)."
        )

    matched = detect_injection_patterns(stripped)
    sanitized = _DELIMITER_TAG_RE.sub("", stripped).strip()
    return sanitized, matched


class SlidingWindowRateLimiter:
    """Thread-safe-for-asyncio in-memory sliding-window per-IP rate limiter."""

    def __init__(self, max_requests_per_minute: int) -> None:
        self.max_requests = max_requests_per_minute
        self.window_seconds = 60.0
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, client_key: str, now: float | None = None) -> tuple[bool, int]:
        """Check whether client_key may proceed; returns (allowed, retry_after_seconds)."""
        current = now if now is not None else time.monotonic()
        cutoff = current - self.window_seconds
        bucket = self._hits[client_key]
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= self.max_requests:
            retry_after = max(1, int(self.window_seconds - (current - bucket[0])) + 1)
            return False, retry_after

        bucket.append(current)
        return True, 0
