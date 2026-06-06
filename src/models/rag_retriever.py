"""
src/models/rag_retriever.py — FAISS-backed RAG retriever.

Loads a pre-built FAISS index and paired Pandas metadata, then provides
a `retrieve()` method that encodes a claim, searches the index, and
returns a structured RAGResult with a truth score and evidence notes.
"""

from __future__ import annotations

import logging
import pickle
import sys
from dataclasses import dataclass, field
from pathlib import Path

# ─── NumPy 2.0 → 1.x compatibility shim ──────────────────────────────────────
# The snopes_metadata.pkl was pickled under NumPy 2.0. When loaded under
# NumPy 1.x, pickle tries to import `numpy._core.*` which doesn't exist.
# We redirect those imports to the equivalent `numpy.core.*` sub-modules
# BEFORE any pickle.load() call.
import numpy.core
import numpy.core.numeric
import numpy.core.multiarray

sys.modules.setdefault("numpy._core", numpy.core)
sys.modules.setdefault("numpy._core.numeric", numpy.core.numeric)
sys.modules.setdefault("numpy._core.multiarray", numpy.core.multiarray)
try:
    import numpy.core._multiarray_umath  # type: ignore[attr-defined]
    sys.modules.setdefault("numpy._core._multiarray_umath", numpy.core._multiarray_umath)
except AttributeError:
    pass
# ─────────────────────────────────────────────────────────────────────────────

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

_EMBEDDER_MODEL = "all-MiniLM-L6-v2"
_TRUE_RATINGS = {"true", "correct", "verified", "mostly true"}


@dataclass
class RAGResult:
    """Structured output from the RAG retriever."""

    truth_score: float          # 0.0 (fake) → 1.0 (true), 0.5 = uncertain
    evidence_notes: str         # Human-readable summary of the top match
    sources: list[str] = field(default_factory=list)  # Titles of matched articles


class RAGRetriever:
    """
    FAISS-backed semantic retriever for fact-check evidence.

    Parameters
    ----------
    index_path:     Path to ``snopes_faiss.index``.
    metadata_path:  Path to ``snopes_metadata.pkl`` (Pandas DataFrame).
    """

    def __init__(self, index_path: str, metadata_path: str) -> None:
        self._index_path = Path(index_path)
        self._metadata_path = Path(metadata_path)
        self._embedder: SentenceTransformer | None = None
        self._index: faiss.Index | None = None
        self._metadata = None
        self._ready = False
        self._load()

    # ─── Private ──────────────────────────────────────────────────────────────

    def _load(self) -> None:
        missing = [p for p in [self._index_path, self._metadata_path] if not p.exists()]
        if missing:
            logger.warning(
                "RAG assets missing: %s. Retriever will return neutral scores.",
                [str(p) for p in missing],
            )
            return
        try:
            logger.info("Loading sentence-transformer '%s'...", _EMBEDDER_MODEL)
            self._embedder = SentenceTransformer(_EMBEDDER_MODEL)

            logger.info("Loading FAISS index from '%s'...", self._index_path)
            self._index = faiss.read_index(str(self._index_path))

            logger.info("Loading metadata from '%s'...", self._metadata_path)
            with open(str(self._metadata_path), "rb") as fh:
                self._metadata = pickle.load(fh)

            self._ready = True
            logger.info("RAGRetriever ready — %d vectors indexed.", self._index.ntotal)
        except Exception as exc:
            logger.exception("Failed to load RAG assets: %s", exc)

    # ─── Public ───────────────────────────────────────────────────────────────

    @property
    def is_ready(self) -> bool:
        return self._ready

    def retrieve(self, claim_text: str, top_k: int = 5) -> RAGResult:
        """
        Retrieve the most semantically similar fact-check entries for a claim.

        Parameters
        ----------
        claim_text: Raw text of the claim to verify.
        top_k:      Number of nearest neighbours to retrieve.
        """
        if not self._ready:
            return RAGResult(
                truth_score=0.5,
                evidence_notes="RAG index unavailable — returning neutral score.",
            )

        query_vec: np.ndarray = self._embedder.encode(  # type: ignore[union-attr]
            [claim_text], convert_to_numpy=True
        )
        faiss.normalize_L2(query_vec)
        distances, indices = self._index.search(query_vec, top_k)  # type: ignore[union-attr]

        sources: list[str] = []
        true_count = 0
        fake_count = 0
        best_evidence = "No high-confidence historical records match this specific claim context."
        best_distance = 0.0

        for rank, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            if idx < 0 or idx >= len(self._metadata):
                continue
            row = self._metadata.iloc[idx]
            title = str(row.get("Title", "Unknown"))
            rating = str(row.get("Rating", "")).strip().lower()
            sources.append(title)
            if rating in _TRUE_RATINGS:
                true_count += 1
            else:
                fake_count += 1
            if rank == 0:
                best_distance = float(dist)
                if dist > 0.60:
                    tag = "✅ Verified" if rating in _TRUE_RATINGS else "❌ Debunked"
                    best_evidence = f"{tag}: '{title}' (similarity={dist:.3f})"

        total = true_count + fake_count
        truth_score = 0.5 if (total == 0 or best_distance < 0.40) else true_count / total

        return RAGResult(
            truth_score=round(truth_score, 4),
            evidence_notes=best_evidence,
            sources=sources,
        )