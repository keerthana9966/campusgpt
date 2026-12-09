"""Tests for GET /health and request correlation middleware."""

import httpx


async def test_health_returns_ok(async_client: httpx.AsyncClient) -> None:
    """Health endpoint returns expected service metadata and status."""
    response = await async_client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["app_name"] == "CampusGPT"
    assert payload["environment"] == "test"
    assert payload["llm_provider"] == "mock"
    assert payload["guardrails_enabled"] is True
    assert "timestamp" in payload
    assert "X-Request-ID" in response.headers


async def test_health_echoes_custom_request_id(async_client: httpx.AsyncClient) -> None:
    """Middleware preserves an incoming X-Request-ID header."""
    response = await async_client.get("/health", headers={"X-Request-ID": "trace-123"})
    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "trace-123"
