"""Health check router."""

from datetime import UTC, datetime

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import JSONResponse

from app.core.config import Settings, get_settings
from app.schemas.health import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Service health check")
async def health_check(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> HealthResponse | JSONResponse:
    """Return service readiness, status, and non-sensitive runtime configuration."""
    ready = bool(getattr(request.app.state, "ready", True))
    payload = HealthResponse(
        status="ok" if ready else "starting",
        ready=ready,
        app_name=settings.app_name,
        environment=settings.app_env,
        version=settings.app_version,
        llm_provider=settings.llm_provider,
        guardrails_enabled=settings.guardrails_enabled,
        demo_mode=settings.demo_mode,
        max_query_length=settings.max_query_length,
        rate_limit_per_minute=settings.rate_limit_per_minute,
        timestamp=datetime.now(UTC),
    )
    if not ready:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload.model_dump(mode="json"),
        )
    return payload
