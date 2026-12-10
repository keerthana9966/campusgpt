"""Factory selecting primary and fallback LLM adapters from Settings."""

from app.core.config import Settings
from app.core.logging import get_logger
from app.llm.base import BaseLLM, LLMError
from app.llm.gemini import GeminiLLM
from app.llm.groq import GroqLLM
from app.llm.mock import MockLLM
from app.llm.ollama import OllamaLLM
from app.llm.resilient import ResilientLLM

logger = get_logger("app.llm.factory")


def _build_adapter(
    provider: str,
    settings: Settings,
    model_override: str = "",
    max_attempts: int = 3,
) -> BaseLLM:
    if provider == "gemini":
        return GeminiLLM(
            api_key=settings.gemini_api_key,
            model=model_override or settings.gemini_model,
            max_attempts=max_attempts,
        )
    if provider == "groq":
        return GroqLLM(
            api_key=settings.groq_api_key,
            model=model_override or settings.groq_model,
            max_attempts=max_attempts,
        )
    if provider == "ollama":
        return OllamaLLM(
            base_url=settings.ollama_base_url,
            model=model_override or settings.ollama_model,
            max_attempts=max_attempts,
        )
    if provider == "mock":
        return MockLLM(model=model_override or "mock-rag-v1")
    raise LLMError(f"Unsupported LLM_PROVIDER: {provider}")


def create_llm(settings: Settings) -> BaseLLM:
    """Instantiate the configured primary LLM wrapped with optional single-shot fallback."""
    primary = _build_adapter(settings.llm_provider, settings, max_attempts=3)
    fallback: BaseLLM | None = None
    fb_provider = settings.llm_fallback_provider.strip()
    fb_model = settings.llm_fallback_model.strip()
    if fb_provider and (
        fb_provider != settings.llm_provider or (fb_model and fb_model != primary.model)
    ):
        try:
            fallback = _build_adapter(
                fb_provider,
                settings,
                model_override=fb_model,
                max_attempts=1,
            )
        except LLMError as exc:
            logger.warning(
                "llm_fallback_disabled",
                extra={"extra_fields": {"fallback_provider": fb_provider, "reason": str(exc)}},
            )
    if fallback is None and not isinstance(primary, ResilientLLM):
        return ResilientLLM(primary=primary, fallback=None)
    return ResilientLLM(primary=primary, fallback=fallback)
