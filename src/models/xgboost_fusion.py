"""
src/models/xgboost_fusion.py — Late-fusion XGBoost inference wrapper.

Loads the trained multimodal XGBoost classifier and exposes a `predict()`
method that builds the exact 7-column named DataFrame the model expects,
returning a typed FusionResult dataclass.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import xgboost as xgb

logger = logging.getLogger(__name__)

# Map numeric XGBoost class indices → human-readable verdicts.
# Note: class 4 is intentionally absent — it was not present in training data.
_VERDICT_MAP: dict[int, str] = {
    0: "True",
    1: "Fake Text",
    2: "Misleading Context",
    3: "Fake Image",
    5: "Manipulated Multimodal",
}

# Exact feature names stored in the trained model (order matters for XGBoost).
# roberta_prob_0 → P(True), roberta_prob_1 → P(Fake Text), etc.
_FEATURE_NAMES = [
    "roberta_prob_0",
    "roberta_prob_1",
    "roberta_prob_2",
    "roberta_prob_3",
    "roberta_prob_5",
    "clip_visual_score",
    "rag_score",
]


@dataclass
class FusionResult:
    """Structured output from the XGBoost fusion model."""

    is_deepfake: bool
    confidence: float
    verdict_label: str
    raw_class: int
    feature_contributions: dict[str, float] | None = None


class XGBoostFuser:
    """
    Wrapper around the trained XGBoost late-fusion classifier.

    Parameters
    ----------
    model_path:
        Filesystem path to the serialised ``multimodal_xgboost_fuser.json`` file.
    """

    def __init__(self, model_path: str) -> None:
        self._model_path = Path(model_path)
        self._model: xgb.XGBClassifier | None = None
        self._ready = False
        self._load()

    # ─── Private ──────────────────────────────────────────────────────────────

    def _load(self) -> None:
        if not self._model_path.exists():
            logger.warning(
                "XGBoost model not found at '%s'. Running in RAG-only fallback mode.",
                self._model_path,
            )
            return
        try:
            self._model = xgb.XGBClassifier()
            self._model.load_model(str(self._model_path))
            self._ready = True
            logger.info("XGBoost fusion model loaded from '%s'.", self._model_path)
        except Exception:
            logger.exception("Failed to load XGBoost model")

    # ─── Public ───────────────────────────────────────────────────────────────

    @property
    def is_ready(self) -> bool:
        """True if the model was loaded successfully."""
        return self._ready

    def predict(
        self,
        roberta_fake_text_prob: float,
        clip_score: float,
        rag_score: float,
        roberta_prob_0: float | None = None,
        roberta_prob_2: float = 0.0,
        roberta_prob_3: float = 0.0,
        roberta_prob_5: float = 0.0,
    ) -> FusionResult:
        """
        Run a single inference pass using the 7 features the model was trained on.

        Parameters
        ----------
        roberta_fake_text_prob:
            RoBERTa class-1 (Fake Text) probability (0–1).
        clip_score:
            CLIP image-text alignment score (0–1).
        rag_score:
            Truth score returned by the RAG retriever (0–1).
        roberta_prob_0:
            Optional RoBERTa class-0 (True) probability. Defaults to
            ``1.0 - roberta_fake_text_prob`` when omitted.
        roberta_prob_2:
            Optional RoBERTa class-2 (Misleading Context) probability.
        roberta_prob_3:
            Optional RoBERTa class-3 (Fake Image) probability.
        roberta_prob_5:
            Optional RoBERTa class-5 (Manipulated Multimodal) probability.

        Returns
        -------
        FusionResult
        """
        if not self._ready or self._model is None:
            # Graceful degradation: derive verdict from RAG score alone.
            is_fake = rag_score < 0.5
            return FusionResult(
                is_deepfake=is_fake,
                confidence=round(abs(rag_score - 0.5) * 2, 4),
                verdict_label="RAG-Only Mode (model unavailable)",
                raw_class=-1,
            )

        # Build a named DataFrame that exactly matches the 7 features the model
        # was trained on. XGBoost 2.x enforces feature-name validation when the
        # model was trained with named columns — passing an anonymous numpy array
        # raises `feature_names mismatch`.
        prob_0 = (1.0 - roberta_fake_text_prob) if roberta_prob_0 is None else roberta_prob_0
        feature_row = pd.DataFrame([{
            "roberta_prob_0": prob_0,                  # P(True)
            "roberta_prob_1": roberta_fake_text_prob,  # P(Fake Text)
            "roberta_prob_2": roberta_prob_2,          # P(Misleading)
            "roberta_prob_3": roberta_prob_3,          # P(Fake Image)
            "roberta_prob_5": roberta_prob_5,          # P(Manipulated)
            "clip_visual_score": clip_score,
            "rag_score": rag_score,
        }])

        raw_class = int(self._model.predict(feature_row)[0])
        probabilities = self._model.predict_proba(feature_row)[0]
        confidence = float(probabilities.max())
        verdict_label = _VERDICT_MAP.get(raw_class, "Unclassified Variance")
        is_deepfake = raw_class != 0  # class 0 == "True" (not a deepfake)

        contributions = self._compute_shap_contributions(feature_row, int(probabilities.argmax()))

        return FusionResult(
            is_deepfake=is_deepfake,
            confidence=round(confidence, 4),
            verdict_label=verdict_label,
            raw_class=raw_class,
            feature_contributions=contributions,
        )

    def _compute_shap_contributions(
        self, feature_row: pd.DataFrame, class_idx: int
    ) -> dict[str, float] | None:
        """Compute native TreeSHAP feature attributions via XGBoost pred_contribs."""
        if self._model is None:
            return None
        try:
            booster = self._model.get_booster()
            dmatrix = xgb.DMatrix(feature_row)
            contribs = booster.predict(dmatrix, pred_contribs=True)
            if contribs.ndim == 3:
                row_contribs = contribs[0, class_idx, : len(_FEATURE_NAMES)]
            else:
                row_contribs = contribs[0, : len(_FEATURE_NAMES)]
            return {
                name: round(float(val), 4)
                for name, val in zip(_FEATURE_NAMES, row_contribs)
            }
        except Exception:
            logger.exception("Failed to compute SHAP feature contributions")
            return None