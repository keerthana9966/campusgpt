"""FastAPI application entrypoint and middleware configuration."""

import time
import uuid
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.ask import router as ask_router
from app.api.health import router as health_router
from app.api.ingest import router as ingest_router
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging, get_logger, request_id_ctx
from app.core.security import GuardrailError, SlidingWindowRateLimiter
from app.llm.base import LLMError


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)
    logger = get_logger("app.main")

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description="Grounded RAG assistant for college regulations and placement FAQs.",
    )
    if settings is not None:
        app.dependency_overrides[get_settings] = lambda: resolved_settings

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    rate_limiter = SlidingWindowRateLimiter(resolved_settings.rate_limit_per_minute)

    @app.exception_handler(GuardrailError)
    async def guardrail_exception_handler(request: Request, exc: GuardrailError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"detail": str(exc)},
        )

    @app.exception_handler(LLMError)
    async def llm_exception_handler(request: Request, exc: LLMError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content={"detail": str(exc)},
        )

    @app.middleware("http")
    async def request_context_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        token = request_id_ctx.set(req_id)
        start = time.perf_counter()
        try:
            if request.url.path != "/health":
                client_ip = request.client.host if request.client else "unknown"
                allowed, retry_after = rate_limiter.allow(client_ip)
                if not allowed:
                    return JSONResponse(
                        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                        content={"detail": "Rate limit exceeded. Please retry shortly."},
                        headers={"Retry-After": str(retry_after), "X-Request-ID": req_id},
                    )
            response = await call_next(request)
        finally:
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            logger.info(
                "request_completed",
                extra={
                    "extra_fields": {
                        "method": request.method,
                        "path": request.url.path,
                        "latency_ms": elapsed_ms,
                    }
                },
            )
            request_id_ctx.reset(token)
        response.headers["X-Request-ID"] = req_id
        return response

    app.include_router(health_router)
    app.include_router(ingest_router)
    app.include_router(ask_router)
    return app


app = create_app()
