"""Health check response schema."""

from datetime import datetime

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Schema returned by GET /health."""

    status: str
    app_name: str
    environment: str
    version: str
    llm_provider: str
    guardrails_enabled: bool
    timestamp: datetime
