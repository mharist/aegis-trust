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

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.endpoints import router as verify_router, _get_fuser, _get_retriever
from src.core.config import settings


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

# ─── Routers ──────────────────────────────────────────────────────────────────
# Mounts src/api/endpoints.py router at /api, exposing POST /api/verify
app.include_router(verify_router, prefix="/api", tags=["Verification"])


# ─── Health Probe ─────────────────────────────────────────────────────────────
@app.get("/health", tags=["Health"])
async def health_check():
    """Liveness probe — returns 200 OK when the service is up."""
    return {"status": "ok", "service": "aegistrust"}