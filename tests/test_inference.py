# tests/test_inference.py
from src.models.rag_retriever import RAGRetriever
from src.models.xgboost_fusion import XGBoostFuser


def test_rag_graceful_fallback_when_assets_missing(tmp_path):
    """Verify RAGRetriever returns a neutral 0.5 score when assets are unavailable."""
    retriever = RAGRetriever(
        index_path=str(tmp_path / "missing.index"),
        metadata_path=str(tmp_path / "missing.pkl"),
    )

    assert not retriever.is_ready
    result = retriever.retrieve("Any claim text")
    assert result.truth_score == 0.5
    assert isinstance(result.evidence_notes, str)
    assert result.sources == []


def test_xgboost_fuser_graceful_fallback_when_model_missing(tmp_path):
    """Verify XGBoostFuser falls back to RAG-only mode when model weights are missing."""
    fuser = XGBoostFuser(model_path=str(tmp_path / "missing_model.json"))

    assert not fuser.is_ready

    fake_result = fuser.predict(
        roberta_fake_text_prob=0.9,
        clip_score=0.2,
        rag_score=0.0,
    )
    assert fake_result.is_deepfake is True
    assert fake_result.raw_class == -1
    assert 0.0 <= fake_result.confidence <= 1.0
    assert fake_result.feature_contributions is None

    true_result = fuser.predict(
        roberta_fake_text_prob=0.1,
        clip_score=0.9,
        rag_score=1.0,
    )
    assert true_result.is_deepfake is False
    assert true_result.raw_class == -1
    assert 0.0 <= true_result.confidence <= 1.0
