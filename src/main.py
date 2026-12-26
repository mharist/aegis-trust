"""
src/main.py — FastAPI application factory (modular / Docker entry point).

This module is the canonical app factory for the src/ modular architecture.
It wires together all components: CORS middleware, the verification router
from src/api/endpoints.py, and a /health probe.

Run via:
    uvicorn src.main:app --host 0.0.0.0 --port 8000

Or via the Dockerfile CMD:
    sh -c "uvicorn src.main:app --host 0.0.0.0 --port ${PORT}"
"""

from contextlib import asynccontextmanager
import logging
import time
from uuid import uuid4

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

from src.api.endpoints import _get_fuser, _get_retriever
from src.api.endpoints import router as verify_router
from src.core.metrics import metrics
from src.core.security import require_api_key

logger = logging.getLogger("aegistrust")


# ─── Lifespan: eager model loading at startup ─────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Eagerly load ML models during startup so the first request isn't slow.
    The lazy singletons in endpoints.py are initialised here; subsequent
    calls to _get_fuser() / _get_retriever() return the cached instances.
    """
    _get_fuser()
    _get_retriever()
    yield
    # Shutdown cleanup (if needed) goes here


# ─── App Factory ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="AegisTrust — Enterprise Multimodal Deepfake Detection Engine",
    description=(
        "Multimodal deepfake verification service combining "
        "late-fusion XGBoost and FAISS-backed RAG reasoning."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ─── CORS ─────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # Tighten in production via settings
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Request ID & Timing Middleware ──────────────────────────────────────────
@app.middleware("http")
async def add_request_id_and_timing(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or str(uuid4())
    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Request-ID"] = request_id
    metrics.record_request(request.method, request.url.path, response.status_code, duration_ms)
    logger.info(
        "%s %s status=%s duration_ms=%s request_id=%s",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
        request_id,
    )
    return response


# ─── Routers ──────────────────────────────────────────────────────────────────
# Mounts src/api/endpoints.py router at /api, exposing POST /api/verify
app.include_router(
    verify_router,
    prefix="/api",
    tags=["Verification"],
    dependencies=[Depends(require_api_key)],
)


# ─── Health & Metrics Probes ──────────────────────────────────────────────────
@app.get("/health", tags=["Health"])
async def health_check():
    """Liveness probe — returns 200 OK when the service is up."""
    return {"status": "ok", "service": "aegistrust"}


@app.get("/metrics", tags=["Observability"], response_class=PlainTextResponse)
async def prometheus_metrics():
    """Expose Prometheus-compatible text metrics."""
    return PlainTextResponse(
        content=metrics.render_prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )