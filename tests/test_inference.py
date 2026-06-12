"""
test_inference.py

Integration tests for the prediction pipeline.

These tests require trained model artifacts to be present
in the ``artifacts/`` directory.
"""

import pytest

from src.config import MODEL_PATH, TFIDF_PATH, QUESTION_COUNTS_PATH


# ============================================================
# SKIP IF ARTIFACTS MISSING
# ============================================================

_artifacts_exist = (
    MODEL_PATH.exists()
    and TFIDF_PATH.exists()
    and QUESTION_COUNTS_PATH.exists()
)

skip_no_artifacts = pytest.mark.skipif(
    not _artifacts_exist,
    reason="Trained model artifacts not found — run training first",
)


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture(scope="module")
def predictor():
    from src.inference import DuplicateQuestionPredictor
    return DuplicateQuestionPredictor()


# ============================================================
# TESTS
# ============================================================

@skip_no_artifacts
class TestPrediction:
    """Test the predict() method output structure."""

    def test_output_keys(self, predictor):
        result = predictor.predict(
            "What is AI?", "Explain artificial intelligence"
        )
        assert "prediction" in result
        assert "label" in result
        assert "confidence" in result

    def test_prediction_binary(self, predictor):
        result = predictor.predict("Hello", "World")
        assert result["prediction"] in (0, 1)

    def test_label_values(self, predictor):
        result = predictor.predict("Hello", "World")
        assert result["label"] in ("Duplicate", "Not Duplicate")

    def test_confidence_range(self, predictor):
        result = predictor.predict("Hello", "World")
        assert 0 <= result["confidence"] <= 100

    def test_identical_questions_high_confidence(self, predictor):
        result = predictor.predict(
            "What is machine learning?",
            "What is machine learning?",
        )
        assert result["confidence"] > 50

    def test_unrelated_questions(self, predictor):
        result = predictor.predict(
            "What is the capital of France?",
            "How to cook pasta at home?",
        )
        assert result["prediction"] == 0


@skip_no_artifacts
class TestBatchPrediction:
    """Test batch prediction."""

    def test_batch_returns_list(self, predictor):
        pairs = [
            ("What is AI?", "Explain AI"),
            ("Hello", "World"),
        ]
        results = predictor.predict_batch(pairs)
        assert isinstance(results, list)
        assert len(results) == 2

    def test_batch_handles_errors(self, predictor):
        pairs = [
            ("Valid question", "Another valid question"),
            ("", ""),  # should produce an error entry
        ]
        results = predictor.predict_batch(pairs)
        assert len(results) == 2


@skip_no_artifacts
class TestFeatureValues:
    """Test feature value extraction."""

    def test_feature_values_dict(self, predictor):
        vals = predictor.get_feature_values("Hello world", "Hello earth")
        assert isinstance(vals, dict)
        assert len(vals) == 25  # 22 handcrafted + 3 frequency

    def test_feature_values_numeric(self, predictor):
        vals = predictor.get_feature_values("Hello", "World")
        for v in vals.values():
            assert isinstance(v, (int, float))


@skip_no_artifacts
class TestValidation:
    """Test input validation."""

    def test_empty_question_raises(self, predictor):
        with pytest.raises(ValueError):
            predictor.predict("", "hello")

    def test_non_string_raises(self, predictor):
        with pytest.raises(TypeError):
            predictor.predict(123, "hello")
