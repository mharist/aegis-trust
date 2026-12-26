"""
src/models/llm_explainer.py — Low-token LLM explanation (Groq primary, Gemini fallback).
"""

import logging

import httpx

from src.core.config import settings

logger = logging.getLogger(__name__)

_GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def generate_explanation(
    claim_text: str,
    verdict_label: str,
    sources: list[str],
) -> str | None:
    """Generate a 1-sentence explanation using Groq (primary) or Gemini (fallback)."""
    if not settings.GROQ_API_KEY and not settings.GEMINI_API_KEY:
        return None

    top_sources = "; ".join(sources[:3]) if sources else "No matching fact-checks"
    prompt = (
        f"Claim: {claim_text[:300]}\n"
        f"Verdict: {verdict_label}\n"
        f"Evidence titles: {top_sources[:300]}\n"
        "Write 1 concise sentence explaining the verdict."
    )

    if settings.GROQ_API_KEY:
        result = _call_groq(prompt)
        if result:
            return result

    if settings.GEMINI_API_KEY:
        return _call_gemini(prompt)

    return None


def _call_groq(prompt: str) -> str | None:
    try:
        resp = httpx.post(
            _GROQ_URL,
            headers={"Authorization": f"Bearer {settings.GROQ_API_KEY}"},
            json={
                "model": settings.GROQ_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 80,
                "temperature": 0.2,
            },
            timeout=10.0,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception:
        logger.warning("Groq explanation failed; trying Gemini fallback.")
        return None


def _call_gemini(prompt: str) -> str | None:
    try:
        url = _GEMINI_URL.format(model=settings.GEMINI_MODEL)
        resp = httpx.post(
            url,
            params={"key": settings.GEMINI_API_KEY},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"maxOutputTokens": 80, "temperature": 0.2},
            },
            timeout=10.0,
        )
        resp.raise_for_status()
        return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception:
        logger.warning("Gemini explanation failed.")
        return None
