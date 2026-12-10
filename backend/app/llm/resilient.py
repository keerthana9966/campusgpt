"""Resilient LLM wrapper handling fallback provider and active provider/model metadata."""

from collections.abc import AsyncIterator

from app.core.logging import get_logger
from app.llm.base import BaseLLM, LLMError
from app.llm.retry import redact_secrets

logger = get_logger("app.llm.resilient")


class ResilientLLM:
    """Wraps a primary BaseLLM with an optional single-shot fallback provider."""

    def __init__(self, primary: BaseLLM, fallback: BaseLLM | None = None) -> None:
        self.primary = primary
        self.fallback = fallback
        self.provider_name = primary.provider_name
        self.model = primary.model

    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        text, _provider, _model = await self.generate_with_meta(system_prompt, user_prompt)
        return text

    async def generate_with_meta(
        self, system_prompt: str, user_prompt: str
    ) -> tuple[str, str, str]:
        """Generate completion, falling back once if primary fails after retries."""
        try:
            text = await self.primary.generate(system_prompt, user_prompt)
            logger.info(
                "llm_answered",
                extra={
                    "extra_fields": {
                        "provider": self.primary.provider_name,
                        "model": self.primary.model,
                        "fallback_used": False,
                    }
                },
            )
            return text, self.primary.provider_name, self.primary.model
        except Exception as primary_exc:
            sanitized_err = redact_secrets(str(primary_exc))
            if self.fallback is None:
                logger.error(
                    "llm_primary_failed_no_fallback",
                    extra={
                        "extra_fields": {
                            "provider": self.primary.provider_name,
                            "model": self.primary.model,
                            "error": sanitized_err,
                        }
                    },
                )
                raise LLMError(sanitized_err) from primary_exc

            logger.warning(
                "llm_primary_failed_calling_fallback",
                extra={
                    "extra_fields": {
                        "primary_provider": self.primary.provider_name,
                        "primary_model": self.primary.model,
                        "fallback_provider": self.fallback.provider_name,
                        "fallback_model": self.fallback.model,
                        "error": sanitized_err,
                    }
                },
            )
            try:
                text = await self.fallback.generate(system_prompt, user_prompt)
            except Exception as fb_exc:
                fb_err = redact_secrets(str(fb_exc))
                logger.error(
                    "llm_fallback_failed",
                    extra={
                        "extra_fields": {
                            "fallback_provider": self.fallback.provider_name,
                            "fallback_model": self.fallback.model,
                            "error": fb_err,
                        }
                    },
                )
                raise LLMError(f"Primary and fallback LLM failed: {fb_err}") from fb_exc

            logger.info(
                "llm_answered",
                extra={
                    "extra_fields": {
                        "provider": self.fallback.provider_name,
                        "model": self.fallback.model,
                        "fallback_used": True,
                    }
                },
            )
            return text, self.fallback.provider_name, self.fallback.model

    async def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
        state: dict[str, str] = {}
        async for token in self.stream_with_meta(system_prompt, user_prompt, state):
            yield token

    async def stream_with_meta(
        self,
        system_prompt: str,
        user_prompt: str,
        state: dict[str, str],
    ) -> AsyncIterator[str]:
        """Stream tokens; fall back once only if zero tokens have been emitted so far."""
        tokens_sent = 0
        state["provider"] = self.primary.provider_name
        state["model"] = self.primary.model
        try:
            async for token in self.primary.stream(system_prompt, user_prompt):
                tokens_sent += 1
                yield token
            logger.info(
                "llm_answered",
                extra={
                    "extra_fields": {
                        "provider": self.primary.provider_name,
                        "model": self.primary.model,
                        "fallback_used": False,
                        "stream": True,
                    }
                },
            )
            return
        except Exception as primary_exc:
            sanitized_err = redact_secrets(str(primary_exc))
            if tokens_sent > 0:
                logger.error(
                    "llm_mid_stream_failure",
                    extra={
                        "extra_fields": {
                            "provider": self.primary.provider_name,
                            "model": self.primary.model,
                            "tokens_sent": tokens_sent,
                            "error": sanitized_err,
                        }
                    },
                )
                raise LLMError(sanitized_err) from primary_exc

            if self.fallback is None:
                logger.error(
                    "llm_stream_failed_no_fallback",
                    extra={
                        "extra_fields": {
                            "provider": self.primary.provider_name,
                            "model": self.primary.model,
                            "error": sanitized_err,
                        }
                    },
                )
                raise LLMError(sanitized_err) from primary_exc

            logger.warning(
                "llm_stream_failed_before_tokens_calling_fallback",
                extra={
                    "extra_fields": {
                        "primary_provider": self.primary.provider_name,
                        "fallback_provider": self.fallback.provider_name,
                        "fallback_model": self.fallback.model,
                        "error": sanitized_err,
                    }
                },
            )

        state["provider"] = self.fallback.provider_name
        state["model"] = self.fallback.model
        try:
            async for token in self.fallback.stream(system_prompt, user_prompt):
                yield token
        except Exception as fb_exc:
            fb_err = redact_secrets(str(fb_exc))
            logger.error(
                "llm_fallback_stream_failed",
                extra={
                    "extra_fields": {
                        "fallback_provider": self.fallback.provider_name,
                        "fallback_model": self.fallback.model,
                        "error": fb_err,
                    }
                },
            )
            raise LLMError(fb_err) from fb_exc

        logger.info(
            "llm_answered",
            extra={
                "extra_fields": {
                    "provider": self.fallback.provider_name,
                    "model": self.fallback.model,
                    "fallback_used": True,
                    "stream": True,
                }
            },
        )
