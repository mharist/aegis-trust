"""
src/api/endpoints.py — API route handlers.

Exposes:
    POST /api/verify   — Run deepfake verification pipeline
"""

import logging

from fastapi import APIRouter, HTTPException

from src.core.config import settings
from src.core.metrics import metrics
from src.models.llm_explainer import generate_explanation
from src.models.rag_retriever import RAGResult, RAGRetriever
from src.models.xgboost_fusion import FusionResult, XGBoostFuser
from src.schemas.verification import (
    BatchVerificationRequest,
    BatchVerificationResponse,
    VerificationRequest,
    VerificationResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter()

# Lazy-loaded singletons (initialised on first request if not pre-loaded)
_fuser: XGBoostFuser | None = None
_retriever: RAGRetriever | None = None


def _get_fuser() -> XGBoostFuser:
    global _fuser
    if _fuser is None:
        _fuser = XGBoostFuser(model_path=settings.XGBOOST_MODEL_PATH)
    return _fuser


def _get_retriever() -> RAGRetriever:
    global _retriever
    if _retriever is None:
        _retriever = RAGRetriever(
            index_path=settings.FAISS_INDEX_PATH,
            metadata_path=settings.FAISS_METADATA_PATH,
        )
    return _retriever


def _run_verification(payload: VerificationRequest) -> VerificationResponse:
    """Execute RAG retrieval and XGBoost fusion for a single claim."""
    if settings.ENABLE_RAG:
        retriever = _get_retriever()
        rag_result = retriever.retrieve(
            claim_text=payload.claim_text,
            top_k=settings.RAG_TOP_K,
        )
    else:
        rag_result = RAGResult(
            truth_score=0.5,
            evidence_notes="RAG verification disabled via ENABLE_RAG=false.",
            sources=[],
        )

    if settings.ENABLE_XGBOOST_FUSION:
        fuser = _get_fuser()
        fusion_result = fuser.predict(
            roberta_fake_text_prob=payload.roberta_fake_text_prob,
            clip_score=payload.clip_visual_score,
            rag_score=rag_result.truth_score,
            roberta_prob_0=payload.roberta_prob_0,
            roberta_prob_2=payload.roberta_prob_2,
            roberta_prob_3=payload.roberta_prob_3,
            roberta_prob_5=payload.roberta_prob_5,
        )
    else:
        is_fake = rag_result.truth_score < 0.5
        fusion_result = FusionResult(
            is_deepfake=is_fake,
            confidence=round(abs(rag_result.truth_score - 0.5) * 2, 4),
            verdict_label="XGBoost Fusion Disabled (RAG-only)",
            raw_class=-1,
        )

    metrics.record_verification(fusion_result.is_deepfake)
    llm_explanation = generate_explanation(
        claim_text=payload.claim_text,
        verdict_label=fusion_result.verdict_label,
        sources=rag_result.sources,
    )

    return VerificationResponse(
        media_id=payload.media_id,
        is_deepfake=fusion_result.is_deepfake,
        confidence=fusion_result.confidence,
        verdict_label=fusion_result.verdict_label,
        rag_truth_score=rag_result.truth_score,
        rag_evidence=rag_result.evidence_notes,
        retrieved_sources=rag_result.sources,
        feature_contributions=fusion_result.feature_contributions,
        llm_explanation=llm_explanation,
    )


@router.post(
    "/verify",
    response_model=VerificationResponse,
    summary="Verify a media claim for deepfake signals",
)
async def verify(payload: VerificationRequest) -> VerificationResponse:
    """
    Run the full multimodal deepfake verification pipeline.

    1. Retrieve RAG evidence from the FAISS index.
    2. Fuse all features with XGBoost to produce a final verdict.
    """
    try:
        return _run_verification(payload)
    except Exception as exc:
        logger.exception("Verification pipeline error")
        raise HTTPException(status_code=500, detail=f"Pipeline error: {exc}") from exc


@router.post(
    "/verify/batch",
    response_model=BatchVerificationResponse,
    summary="Verify a batch of media claims (up to 50)",
)
async def verify_batch(payload: BatchVerificationRequest) -> BatchVerificationResponse:
    """Run the multimodal verification pipeline for a batch of claims."""
    try:
        results = [_run_verification(item) for item in payload.items]
        return BatchVerificationResponse(total=len(results), results=results)
    except Exception as exc:
        logger.exception("Batch verification pipeline error")
        raise HTTPException(status_code=500, detail=f"Pipeline error: {exc}") from exc
