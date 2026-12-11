"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings validated via Pydantic v2."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "CampusGPT"
    app_env: Literal["development", "staging", "production", "test"] = "development"
    app_version: str = "0.1.0"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    demo_mode: bool = False
    warmup_on_startup: bool | None = None
    static_dir: str = ""

    # LLM Provider
    llm_provider: Literal["gemini", "groq", "ollama", "mock"] = "gemini"
    llm_fallback_provider: Literal["", "gemini", "groq", "ollama", "mock"] = ""
    llm_fallback_model: str = ""
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    groq_api_key: str = ""
    groq_model: str = "llama-3.1-8b-instant"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"

    # Models & Storage
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    chroma_persist_dir: str = "data/chroma"
    chroma_collection_name: str = "campusgpt_chunks"
    bm25_index_path: str = "data/bm25/index.pkl"
    raw_data_dir: str = "data/raw"

    # Chunking
    chunk_size: int = Field(default=500, ge=50, le=2000)
    chunk_overlap: int = Field(default=80, ge=0, le=500)

    # Retrieval & Abstention
    top_k: int = Field(default=5, ge=1, le=20)
    retrieval_candidates: int = Field(default=10, ge=5, le=100)
    rrf_k: int = Field(default=60, ge=1, le=200)
    rerank_abstain_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    rerank_max_chars: int = Field(default=800, ge=200, le=4000)

    # Guardrails & API Protection
    guardrails_enabled: bool = True
    max_query_length: int = Field(default=1000, ge=10, le=10000)
    max_history_turns: int = Field(default=3, ge=0, le=10)
    rate_limit_per_minute: int = Field(default=20, ge=1, le=1000)
    cors_origins: str = "http://localhost:5173,http://localhost:3000"

    @field_validator("chunk_overlap")
    @classmethod
    def validate_overlap(cls, v: int, info: object) -> int:
        """Ensure chunk overlap is strictly smaller than chunk size."""
        data = getattr(info, "data", {})
        chunk_size = data.get("chunk_size", 500)
        if v >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return v

    @property
    def cors_origins_list(self) -> list[str]:
        """Return parsed list of allowed CORS origins."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def should_warmup(self) -> bool:
        """Whether lifespan should run the startup warm-up query before /health reports ready."""
        if self.warmup_on_startup is not None:
            return self.warmup_on_startup
        return self.app_env != "test"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
