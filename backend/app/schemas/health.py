"""Health check response schema."""

from datetime import datetime

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Schema returned by GET /health."""

    status: str
    ready: bool = True
    app_name: str
    environment: str
    version: str
    llm_provider: str
    guardrails_enabled: bool
    demo_mode: bool = False
    max_query_length: int = 1000
    rate_limit_per_minute: int = 20
    timestamp: datetime
