"""
src/core/security.py — API key authentication dependency.

Enforces `X-API-Key` header validation on protected routes whenever
`settings.API_SECRET_KEY` is configured to a non-default value.
"""

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

from src.core.config import settings

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def require_api_key(api_key: str | None = Security(_api_key_header)) -> None:
    """Validate the X-API-Key header when API_SECRET_KEY is configured."""
    configured_key = settings.API_SECRET_KEY
    if not configured_key or configured_key == "change-me":
        return
    if api_key != configured_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )
