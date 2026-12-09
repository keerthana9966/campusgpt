"""Factory selecting the configured LLM adapter from Settings."""

from app.core.config import Settings
from app.llm.base import BaseLLM, LLMError
from app.llm.gemini import GeminiLLM
from app.llm.groq import GroqLLM
from app.llm.mock import MockLLM
from app.llm.ollama import OllamaLLM


def create_llm(settings: Settings) -> BaseLLM:
    """Instantiate the configured LLM adapter based on settings.llm_provider."""
    provider = settings.llm_provider
    if provider == "gemini":
        return GeminiLLM(api_key=settings.gemini_api_key, model=settings.gemini_model)
    if provider == "groq":
        return GroqLLM(api_key=settings.groq_api_key, model=settings.groq_model)
    if provider == "ollama":
        return OllamaLLM(base_url=settings.ollama_base_url, model=settings.ollama_model)
    if provider == "mock":
        return MockLLM()
    raise LLMError(f"Unsupported LLM_PROVIDER: {provider}")
