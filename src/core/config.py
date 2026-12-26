"""
src/core/config.py — Centralised application settings.

All values are read from environment variables (or a .env file via
python-dotenv).  Pydantic-Settings provides automatic type coercion
and validation.

Usage
-----
    from src.core.config import settings
    print(settings.APP_PORT)
"""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ─── Server ───────────────────────────────────────────────────────────────
    APP_HOST: str = Field(default="0.0.0.0")
    APP_PORT: int = Field(default=8000)
    APP_RELOAD: bool = Field(default=False)
    APP_LOG_LEVEL: str = Field(default="info")

    # ─── Security ─────────────────────────────────────────────────────────────
    API_SECRET_KEY: str = Field(default="change-me")

    # ─── Model Asset Paths ────────────────────────────────────────────────────
    XGBOOST_MODEL_PATH: str = Field(default="assets/multimodal_xgboost_fuser.json")
    FAISS_INDEX_PATH: str = Field(default="assets/snopes_faiss.index")
    FAISS_METADATA_PATH: str = Field(default="assets/snopes_metadata.pkl")

    # ─── RAG / LLM ────────────────────────────────────────────────────────────
    GROQ_API_KEY: str = Field(default="")
    GROQ_MODEL: str = Field(default="llama-3.1-8b-instant")
    GEMINI_API_KEY: str = Field(default="")
    GEMINI_MODEL: str = Field(default="gemini-2.5-flash")
    RAG_TOP_K: int = Field(default=5)

    # ─── Feature Flags ────────────────────────────────────────────────────────
    ENABLE_RAG: bool = Field(default=True)
    ENABLE_XGBOOST_FUSION: bool = Field(default=True)


# Singleton — import this everywhere
settings = Settings()
