"""Shared retry, Retry-After parsing, backoff/jitter, and secret redaction utilities."""

import asyncio
import random
import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import TypeVar

import httpx

from app.core.logging import get_logger
from app.llm.base import LLMError

logger = get_logger("app.llm.retry")

T = TypeVar("T")

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
NON_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({400, 401, 403, 404})
BACKOFF_SCHEDULE_SECONDS: tuple[float, ...] = (1.0, 2.0, 4.0)

_KEY_PARAM_RE = re.compile(r"([?&]key=)[^&\s\"']+", re.IGNORECASE)
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._-]+", re.IGNORECASE)
_GEMINI_KEY_RE = re.compile(r"AIza[A-Za-z0-9_-]{10,}")
_GROQ_KEY_RE = re.compile(r"gsk_[A-Za-z0-9_-]{10,}")


def redact_secrets(text: str) -> str:
    """Mask API keys and Bearer tokens before logging or surfacing errors."""
    masked = _KEY_PARAM_RE.sub(r"\1***", text)
    masked = _BEARER_RE.sub(r"\1***", masked)
    masked = _GEMINI_KEY_RE.sub("AIza***", masked)
    return _GROQ_KEY_RE.sub("gsk_***", masked)


def parse_retry_after(header_value: str | None) -> float | None:
    """Parse HTTP Retry-After header (seconds or HTTP-date) clamped to [0, 30]s."""
    if not header_value:
        return None
    stripped = header_value.strip()
    try:
        seconds = float(stripped)
        return max(0.0, min(seconds, 30.0))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(stripped)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        delta = (dt - datetime.now(UTC)).total_seconds()
        return max(0.0, min(delta, 30.0))
    except (TypeError, ValueError):
        return None


def compute_backoff_delay(
    attempt_index: int,
    retry_after: str | None = None,
    jitter_fn: Callable[[float, float], float] = random.uniform,
) -> float:
    """Compute retry delay using Retry-After when present, else 1s/2s/4s + jitter."""
    parsed_ra = parse_retry_after(retry_after)
    if parsed_ra is not None and parsed_ra > 0:
        return parsed_ra + jitter_fn(0.0, 0.25)

    schedule_idx = min(attempt_index, len(BACKOFF_SCHEDULE_SECONDS) - 1)
    base = BACKOFF_SCHEDULE_SECONDS[schedule_idx]
    return base + jitter_fn(0.0, base * 0.25)


class RetryableHTTPStatusError(LLMError):
    """Raised internally when an upstream LLM call returns a retryable 429/5xx status."""

    def __init__(self, message: str, status_code: int, retry_after: str | None = None) -> None:
        super().__init__(redact_secrets(message))
        self.status_code = status_code
        self.retry_after = retry_after


async def run_with_retry(
    operation: Callable[[], Awaitable[T]],
    provider: str,
    max_attempts: int = 3,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    jitter_fn: Callable[[float, float], float] = random.uniform,
) -> T:
    """Execute an async LLM call retrying up to max_attempts on 429/5xx or transport errors."""
    last_error: Exception | None = None
    for attempt in range(max_attempts):
        try:
            return await operation()
        except RetryableHTTPStatusError as exc:
            last_error = exc
            if attempt >= max_attempts - 1:
                raise
            delay = compute_backoff_delay(attempt, retry_after=exc.retry_after, jitter_fn=jitter_fn)
            logger.warning(
                "llm_retrying_after_status",
                extra={
                    "extra_fields": {
                        "provider": provider,
                        "status_code": exc.status_code,
                        "attempt": attempt + 1,
                        "max_attempts": max_attempts,
                        "delay_seconds": round(delay, 3),
                    }
                },
            )
            await sleep_fn(delay)
        except httpx.RequestError as exc:
            last_error = LLMError(f"{provider} request error: {redact_secrets(str(exc))}")
            if attempt >= max_attempts - 1:
                raise last_error from exc
            delay = compute_backoff_delay(attempt, jitter_fn=jitter_fn)
            logger.warning(
                "llm_retrying_after_network_error",
                extra={
                    "extra_fields": {
                        "provider": provider,
                        "attempt": attempt + 1,
                        "max_attempts": max_attempts,
                        "delay_seconds": round(delay, 3),
                        "error": redact_secrets(str(exc)),
                    }
                },
            )
            await sleep_fn(delay)

    assert last_error is not None
    raise last_error
