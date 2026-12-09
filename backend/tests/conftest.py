"""Shared pytest fixtures for CampusGPT backend tests."""

from collections.abc import AsyncIterator

import httpx
import pytest
from app.core.config import Settings
from app.main import create_app


@pytest.fixture
def test_settings() -> Settings:
    """Provide deterministic test configuration without reading external secrets."""
    return Settings(
        app_env="test",
        llm_provider="mock",
        log_level="INFO",
        guardrails_enabled=True,
    )


@pytest.fixture
async def async_client(test_settings: Settings) -> AsyncIterator[httpx.AsyncClient]:
    """Provide an ASGI httpx AsyncClient wired to the FastAPI app."""
    app = create_app(test_settings)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client
