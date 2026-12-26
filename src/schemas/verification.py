"""
src/schemas/verification.py — Pydantic schemas for the /api/verify endpoint.

Canonical data contract shared by both app.py and the src/ modular layer.

VerificationRequest  — Validated input from the client.
VerificationResponse — Structured JSON response returned to the client.
"""

from __future__ import annotations

from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

# ─── Request ──────────────────────────────────────────────────────────────────

class VerificationRequest(BaseModel):
    """
    Payload sent by the client to the /api/verify endpoint.

    All numeric scores must be in the range [0.0, 1.0].
    """

    media_id: str | None = Field(
        default_factory=lambda: str(uuid4()),
        description="Client-supplied identifier for the media asset (auto-generated if omitted).",
    )
    claim_text: str = Field(
        ...,
        min_length=1,
        max_length=4096,
        description="The textual claim string to query against historical ground truths.",
    )
    clip_visual_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Image-text alignment score from CLIP (Phase 2 output).",
    )
    roberta_fake_text_prob: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Semantic fake text classification probability from RoBERTa (class 1).",
    )
    roberta_prob_0: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional RoBERTa class-0 (True) probability. Defaults to 1 - roberta_fake_text_prob.",
    )
    roberta_prob_2: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Optional RoBERTa class-2 (Misleading Context) probability.",
    )
    roberta_prob_3: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Optional RoBERTa class-3 (Fake Image) probability.",
    )
    roberta_prob_5: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Optional RoBERTa class-5 (Manipulated Multimodal) probability.",
    )
    text_length: int | None = Field(
        default=None,
        ge=0,
        description="Optional character count metadata (not used by the current 7-feature XGBoost model).",
    )
    title_word_count: int | None = Field(
        default=None,
        ge=0,
        description="Optional word count metadata (not used by the current 7-feature XGBoost model).",
    )

    @field_validator("claim_text")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        return v.strip()

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "claim_text": "NASA confirms the moon landing was staged.",
                    "clip_visual_score": 0.21,
                    "roberta_fake_text_prob": 0.87,
                    "text_length": 42,
                    "title_word_count": 8,
                }
            ]
        }
    }


# ─── Response ─────────────────────────────────────────────────────────────────

class VerificationResponse(BaseModel):
    """
    Canonical flat JSON response returned by /api/verify.

    This contract is shared by both the monolithic app.py entry point and
    the modular src/ architecture, ensuring a single wire format.
    """

    media_id: str | None = Field(
        default=None,
        description="Echo of the client-supplied media_id.",
    )
    is_deepfake: bool = Field(
        ...,
        description="True if the ensemble classifier predicts manipulation.",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Model confidence in the verdict (0–1).",
    )
    verdict_label: str = Field(
        ...,
        description="Human-readable classification label.",
    )
    rag_truth_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Aggregated truth score from FAISS fact-check retrieval (0=fake, 1=true, 0.5=uncertain).",
    )
    rag_evidence: str = Field(
        ...,
        description="Evidence note from the top-matching fact-check article.",
    )
    retrieved_sources: list[str] = Field(
        default_factory=list,
        description="Titles of the top-k retrieved fact-check articles.",
    )
    feature_contributions: dict[str, float] | None = Field(
        default=None,
        description="Optional TreeSHAP per-feature attribution scores for the predicted class.",
    )
    llm_explanation: str | None = Field(
        default=None,
        description="Optional 1-sentence RAG explanation from Groq (primary) or Gemini (fallback).",
    )


class BatchVerificationRequest(BaseModel):
    """Batch payload containing 1 to 50 verification requests."""

    items: list[VerificationRequest] = Field(
        ...,
        min_length=1,
        max_length=50,
        description="List of claims to verify (1–50 items per batch).",
    )


class BatchVerificationResponse(BaseModel):
    """Batch response containing ordered verification results."""

    total: int = Field(..., ge=1, description="Number of verified items.")
    results: list[VerificationResponse] = Field(
        ...,
        description="Ordered verification results matching the input items.",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "media_id": "abc-123",
                    "is_deepfake": True,
                    "confidence": 0.94,
                    "verdict_label": "Fake Text",
                    "rag_truth_score": 0.0,
                    "rag_evidence": "❌ Debunked: 'Moon landing conspiracy debunked' (similarity=0.812)",
                    "retrieved_sources": [
                        "Moon landing conspiracy debunked",
                        "Apollo 11: the real story",
                    ],
                }
            ]
        }
    }