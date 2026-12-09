"""Tests for application configuration validation."""

import pytest
from app.core.config import Settings
from pydantic import ValidationError


def test_settings_defaults() -> None:
    """Default chunking, retrieval, and CORS properties parse cleanly."""
    settings = Settings(_env_file=None)
    assert settings.chunk_size == 500
    assert settings.chunk_overlap == 80
    assert settings.top_k == 5
    assert settings.cors_origins_list == ["http://localhost:5173", "http://localhost:3000"]


def test_chunk_overlap_must_be_less_than_chunk_size() -> None:
    """Validation rejects chunk_overlap >= chunk_size."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_size=200, chunk_overlap=200)
