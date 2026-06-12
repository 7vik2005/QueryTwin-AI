"""
inference.py

Production inference engine for QueryTwin AI.

Capabilities
------------
- Load trained XGBoost model + TF-IDF vectoriser + frequency counts
- Single-pair duplicate prediction with confidence score
- SHAP-based feature-level explanations
- Batch prediction for DataFrames / CSV uploads
- Input validation and graceful error handling
"""

from typing import Any, Dict, List, Optional

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack

from src.config import (
    MODEL_PATH,
    N_DENSE_FEATURES,
    QUESTION_COUNTS_PATH,
    TFIDF_MAX_FEATURES,
    TFIDF_PATH,
)
from src.feature_engineering import (
    FREQUENCY_FEATURE_NAMES,
    HANDCRAFTED_FEATURE_NAMES,
    FeatureEngineer,
)
from src.logger import get_logger

logger = get_logger(__name__)


# ============================================================
# PREDICTION ENGINE
# ============================================================

class DuplicateQuestionPredictor:
    """
    Thread-safe prediction engine.

    Loads all trained artifacts once at init and exposes
    ``predict()``, ``predict_batch()``, and ``explain()``.
    """

    def __init__(self):
        logger.info("Loading trained artifacts …")

        self.model = joblib.load(MODEL_PATH)
        logger.info("Model loaded from %s", MODEL_PATH)

        self.tfidf = joblib.load(TFIDF_PATH)
        logger.info("TF-IDF loaded from %s", TFIDF_PATH)

        self.question_counts: Dict[str, int] = joblib.load(
            QUESTION_COUNTS_PATH
        )
        logger.info(
            "Frequency map loaded (%s entries)",
            f"{len(self.question_counts):,}",
        )

        self.feature_engineer = FeatureEngineer()

        # SHAP explainer (lazy-initialised)
        self._shap_explainer = None

        logger.info("All artifacts loaded successfully")

    # --------------------------------------------------------
    # INPUT VALIDATION
    # --------------------------------------------------------

    @staticmethod
    def _validate(question1: str, question2: str) -> None:
        if not isinstance(question1, str) or not isinstance(question2, str):
            raise TypeError("Both questions must be strings")
        if not question1.strip() or not question2.strip():
            raise ValueError("Questions must not be empty")

    # --------------------------------------------------------
    # FEATURE GENERATION
    # --------------------------------------------------------

    def _handcrafted_features(
        self, q1: str, q2: str
    ) -> np.ndarray:
        vec = self.feature_engineer.create_feature_vector(q1, q2)
        return vec.reshape(1, -1)

    def _frequency_features(
        self, q1: str, q2: str
    ) -> np.ndarray:
        f1 = self.question_counts.get(q1, 1)
        f2 = self.question_counts.get(q2, 1)
        return np.array([[f1, f2, f1 + f2]])

    def _tfidf_features(self, q1: str, q2: str):
        q1_vec = self.tfidf.transform([q1])
        q2_vec = self.tfidf.transform([q2])
        return q1_vec, q2_vec

    # --------------------------------------------------------
    # FEATURE MATRIX
    # --------------------------------------------------------

    def create_feature_matrix(self, q1: str, q2: str) -> csr_matrix:
        hc = self._handcrafted_features(q1, q2)
        freq = self._frequency_features(q1, q2)
        dense = np.hstack([hc, freq])
        q1_tfidf, q2_tfidf = self._tfidf_features(q1, q2)
        return hstack([csr_matrix(dense), q1_tfidf, q2_tfidf])

    # --------------------------------------------------------
    # PREDICT (SINGLE PAIR)
    # --------------------------------------------------------

    def predict(
        self, question1: str, question2: str
    ) -> Dict[str, Any]:
        """
        Predict whether two questions are duplicates.

        Returns
        -------
        dict with keys:
            prediction  – 0 or 1
            label       – "Duplicate" / "Not Duplicate"
            confidence  – probability × 100, rounded to 2dp
        """
        self._validate(question1, question2)

        X = self.create_feature_matrix(question1, question2)
        pred = int(self.model.predict(X)[0])
        prob = float(self.model.predict_proba(X)[0][1])

        result = {
            "prediction": pred,
            "label": "Duplicate" if pred == 1 else "Not Duplicate",
            "confidence": round(prob * 100, 2),
        }

        logger.debug(
            "Predict: '%s' vs '%s' → %s (%.1f%%)",
            question1[:40], question2[:40],
            result["label"], result["confidence"],
        )
        return result

    # --------------------------------------------------------
    # PREDICT BATCH
    # --------------------------------------------------------

    def predict_batch(
        self, pairs: List[tuple]
    ) -> List[Dict[str, Any]]:
        """
        Run predictions on a list of ``(q1, q2)`` tuples.
        """
        results = []
        for q1, q2 in pairs:
            try:
                results.append(self.predict(q1, q2))
            except (TypeError, ValueError) as exc:
                results.append({
                    "prediction": -1,
                    "label": "Error",
                    "confidence": 0.0,
                    "error": str(exc),
                })
        return results

    # --------------------------------------------------------
    # SHAP EXPLANATION
    # --------------------------------------------------------

    def explain(
        self, question1: str, question2: str
    ) -> Optional[Dict[str, float]]:
        """
        Return per-feature SHAP contributions for a prediction.

        The 25 handcrafted + frequency features are returned
        individually; TF-IDF features are aggregated into two
        summary values (``tfidf_q1_aggregate``, ``tfidf_q2_aggregate``).

        Returns ``None`` if ``shap`` is not installed.
        """
        try:
            import shap
        except ImportError:
            logger.info("shap not installed — explanation unavailable")
            return None

        if self._shap_explainer is None:
            self._shap_explainer = shap.TreeExplainer(self.model)
            logger.info("SHAP TreeExplainer initialised")

        X = self.create_feature_matrix(question1, question2)
        shap_values = self._shap_explainer.shap_values(X)

        # shap_values may be a list (for binary) or ndarray
        if isinstance(shap_values, list):
            sv = shap_values[1]  # class-1 (duplicate)
        else:
            sv = shap_values
        sv = sv.flatten() if hasattr(sv, "flatten") else np.array(sv).flatten()

        n_dense = N_DENSE_FEATURES
        n_tfidf = TFIDF_MAX_FEATURES

        names = list(HANDCRAFTED_FEATURE_NAMES) + list(FREQUENCY_FEATURE_NAMES)
        vals = list(sv[:n_dense])

        # aggregate TF-IDF
        tfidf_q1_shap = float(np.sum(sv[n_dense: n_dense + n_tfidf]))
        tfidf_q2_shap = float(np.sum(sv[n_dense + n_tfidf:]))
        names += ["tfidf_q1_aggregate", "tfidf_q2_aggregate"]
        vals += [tfidf_q1_shap, tfidf_q2_shap]

        return dict(zip(names, [round(v, 6) for v in vals]))

    # --------------------------------------------------------
    # FEATURE VALUES (for UI display)
    # --------------------------------------------------------

    def get_feature_values(
        self, question1: str, question2: str
    ) -> Dict[str, float]:
        """Return the raw handcrafted + frequency feature values."""
        hc = self._handcrafted_features(question1, question2).flatten()
        freq = self._frequency_features(question1, question2).flatten()
        all_vals = np.concatenate([hc, freq])
        names = list(HANDCRAFTED_FEATURE_NAMES) + list(FREQUENCY_FEATURE_NAMES)
        return dict(zip(names, [round(float(v), 4) for v in all_vals]))


# ============================================================
# SELF-TEST
# ============================================================

if __name__ == "__main__":
    predictor = DuplicateQuestionPredictor()

    result = predictor.predict(
        "What is Artificial Intelligence?",
        "Explain Artificial Intelligence",
    )
    logger.info("Prediction: %s", result)

    explanation = predictor.explain(
        "What is Artificial Intelligence?",
        "Explain Artificial Intelligence",
    )
    if explanation:
        logger.info("Top SHAP features:")
        sorted_feats = sorted(
            explanation.items(), key=lambda x: abs(x[1]), reverse=True
        )
        for name, val in sorted_feats[:10]:
            logger.info("  %-30s : %+.4f", name, val)
