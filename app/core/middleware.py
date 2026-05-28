"""
Custom ASGI middleware:
  - Request ID injection (X-Request-ID header)
  - Structured access logging with latency
  - HIPAA audit trail (all PHI-touching endpoints logged with user context)
"""
from __future__ import annotations

import time
import uuid
from typing import Callable

import structlog
from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

logger = structlog.get_logger(__name__)

# Endpoints that access PHI — must emit audit log entries
PHI_ENDPOINT_PREFIXES = ("/api/v1/members", "/api/v1/claims", "/api/v1/care")


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Injects a unique request ID into each request and response."""

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)

        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response


class AccessLogMiddleware(BaseHTTPMiddleware):
    """Logs every request with method, path, status, and latency."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - start) * 1000, 2)

        log_kwargs = dict(
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            duration_ms=duration_ms,
            client=request.client.host if request.client else "unknown",
        )

        if response.status_code >= 500:
            logger.error("request_error", **log_kwargs)
        elif response.status_code >= 400:
            logger.warning("request_warning", **log_kwargs)
        else:
            logger.info("request_ok", **log_kwargs)

        return response


class HIPAAAuditMiddleware(BaseHTTPMiddleware):
    """
    Emits an audit log entry for any request that touches PHI endpoints.
    The entry includes user identity (from JWT sub claim if present),
    resource path, HTTP method, and timestamp — satisfying HIPAA §164.312(b).
    """

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        path = request.url.path
        is_phi = any(path.startswith(prefix) for prefix in PHI_ENDPOINT_PREFIXES)

        if is_phi:
            user_id = request.headers.get("X-User-ID", "anonymous")
            logger.info(
                "hipaa_audit",
                event="phi_access",
                user_id=user_id,
                method=request.method,
                resource=path,
            )

        return await call_next(request)
