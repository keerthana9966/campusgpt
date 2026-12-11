"""FastAPI application entrypoint, warm-up lifecycle, middleware, and SPA serving."""

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.ask import router as ask_router
from app.api.health import router as health_router
from app.api.ingest import router as ingest_router
from app.core.config import Settings, get_settings
from app.core.deps import get_retriever
from app.core.logging import configure_logging, get_logger, request_id_ctx
from app.core.security import GuardrailError, SlidingWindowRateLimiter
from app.generation.rag import FRIENDLY_LLM_ERROR
from app.llm.base import LLMError
from app.llm.retry import redact_secrets

_RATE_LIMITED_PREFIXES = (
    "/ask",
    "/ingest",
    "/documents",
    "/conversations",
    "/api/ask",
    "/api/ingest",
    "/api/documents",
    "/api/conversations",
)


def _extract_client_ip(request: Request) -> str:
    """Resolve real client IP, honoring reverse-proxy headers (e.g. HF Spaces)."""
    forwarded = request.headers.get("X-Forwarded-For", "").strip()
    if forwarded:
        first_ip = forwarded.split(",")[0].strip()
        if first_ip:
            return first_ip
    real_ip = request.headers.get("X-Real-IP", "").strip()
    if real_ip:
        return real_ip
    return request.client.host if request.client else "unknown"


def _warmup_retriever(settings: Settings) -> int:
    """Load embedding/reranker models and run a warm-up query against the indexed corpus."""
    retriever = get_retriever(settings)
    retriever.retrieve("minimum attendance required", top_k=1, mode="hybrid_rerank")
    return retriever.sparse_store.size


def _resolve_static_dir(settings: Settings) -> Path | None:
    """Return built frontend directory when present for single-container serving."""
    if settings.static_dir.strip():
        candidate = Path(settings.static_dir)
    else:
        candidate = Path(__file__).resolve().parents[1] / "static"
    return candidate if (candidate / "index.html").is_file() else None


def validate_startup_config(settings: Settings, logger: logging.Logger) -> None:
    """Emit startup warnings when Gemini configuration looks missing or invalid."""
    uses_gemini = (
        settings.llm_provider == "gemini"
        or settings.llm_fallback_provider == "gemini"
        or settings.app_env != "test"
    )
    if uses_gemini and not settings.gemini_api_key.strip():
        logger.warning(
            "GEMINI_API_KEY is empty; Gemini requests will fail until configured.",
            extra={"extra_fields": {"issue": "GEMINI_API_KEY is empty"}},
        )
    model_lower = settings.gemini_model.lower()
    if any(bad in model_lower for bad in ("tts", "image", "=")):
        logger.warning(
            "GEMINI_MODEL '%s' appears invalid for text generation (contains tts, image, or =).",
            settings.gemini_model,
            extra={
                "extra_fields": {
                    "issue": "GEMINI_MODEL appears invalid for text generation",
                    "gemini_model": settings.gemini_model,
                }
            },
        )


def create_app(
    settings: Settings | None = None,
    warmup_fn: Callable[[Settings], object] | None = None,
) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)
    logger = get_logger("app.main")
    validate_startup_config(resolved_settings, logger)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        if resolved_settings.should_warmup:
            t0 = time.perf_counter()
            try:
                fn = warmup_fn or _warmup_retriever
                chunk_count = await asyncio.to_thread(fn, resolved_settings)
                app_instance.state.ready = True
                logger.info(
                    "warmup_completed",
                    extra={
                        "extra_fields": {
                            "chunks": chunk_count,
                            "warmup_ms": round((time.perf_counter() - t0) * 1000, 2),
                        }
                    },
                )
            except Exception as exc:
                app_instance.state.ready = False
                logger.error(
                    "warmup_failed",
                    extra={"extra_fields": {"error": redact_secrets(str(exc))}},
                )
        yield

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description="Grounded RAG assistant for college regulations and placement FAQs.",
        lifespan=lifespan,
    )
    app.state.ready = not resolved_settings.should_warmup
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
        logger.error(
            "llm_endpoint_failed",
            extra={
                "extra_fields": {
                    "path": request.url.path,
                    "error": redact_secrets(str(exc)),
                }
            },
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": FRIENDLY_LLM_ERROR},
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
            path = request.url.path
            if path.startswith(_RATE_LIMITED_PREFIXES):
                client_ip = _extract_client_ip(request)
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
    app.include_router(health_router, prefix="/api", include_in_schema=False)
    app.include_router(ingest_router, prefix="/api", include_in_schema=False)
    app.include_router(ask_router, prefix="/api", include_in_schema=False)

    static_root = _resolve_static_dir(resolved_settings)
    if static_root is not None:
        assets_dir = static_root / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="static-assets")
        index_html = static_root / "index.html"
        resolved_static_root = static_root.resolve()

        @app.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")
            if full_path:
                candidate = (resolved_static_root / full_path).resolve()
                if candidate.is_relative_to(resolved_static_root) and candidate.is_file():
                    return FileResponse(candidate)
            return FileResponse(index_html)

    return app


app = create_app()
