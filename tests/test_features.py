"""
test_features.py

Unit tests for the feature engineering module.
"""

import numpy as np
import pytest

from src.feature_engineering import (
    HANDCRAFTED_FEATURE_NAMES,
    FeatureEngineer,
    create_feature_vector,
)


class TestFeatureVector:
    """Tests for create_feature_vector output."""

    def test_shape(self, sample_question_pair):
        q1, q2 = sample_question_pair
        vec = create_feature_vector(q1, q2)
        assert vec.shape == (22,)

    def test_dtype(self, sample_question_pair):
        q1, q2 = sample_question_pair
        vec = create_feature_vector(q1, q2)
        assert vec.dtype == np.float32

    def test_no_nans(self, sample_question_pair):
        q1, q2 = sample_question_pair
        vec = create_feature_vector(q1, q2)
        assert not np.any(np.isnan(vec))

    def test_identical_questions(self, identical_question_pair):
        q1, q2 = identical_question_pair
        vec = create_feature_vector(q1, q2)
        # Common word ratio should be 1.0
        assert vec[6] == pytest.approx(1.0, abs=0.01)

    def test_identical_fuzzy_qratio(self, identical_question_pair):
        q1, q2 = identical_question_pair
        vec = create_feature_vector(q1, q2)
        # fuzz_qratio (index 18) should be 100 for identical text
        assert vec[18] == 100

    def test_empty_inputs(self, empty_question_pair):
        q1, q2 = empty_question_pair
        vec = create_feature_vector(q1, q2)
        assert vec.shape == (22,)
        assert not np.any(np.isnan(vec))

    def test_feature_count_matches_names(self):
        assert len(HANDCRAFTED_FEATURE_NAMES) == 22

    def test_different_questions_lower_similarity(
        self, sample_question_pair, unrelated_question_pair
    ):
        sim_vec = create_feature_vector(*sample_question_pair)
        diff_vec = create_feature_vector(*unrelated_question_pair)
        # common_word_ratio should be higher for similar pair
        assert sim_vec[6] >= diff_vec[6]


class TestFeatureEngineer:
    """Tests for individual FeatureEngineer methods."""

    def setup_method(self):
        self.fe = FeatureEngineer()

    def test_basic_features_length(self):
        feats = self.fe.basic_features("hello world", "hello earth")
        assert len(feats) == 7

    def test_token_features_length(self):
        feats = self.fe.token_features("hello world", "hello earth")
        assert len(feats) == 8

    def test_length_features_length(self):
        feats = self.fe.length_features("hello world", "hello earth")
        assert len(feats) == 3

    def test_fuzzy_features_length(self):
        feats = self.fe.fuzzy_features("hello world", "hello earth")
        assert len(feats) == 4

    def test_common_words_overlap(self):
        feats = self.fe.basic_features("hello world", "hello earth")
        # "hello" is common → common_words = 1
        assert feats[4] == 1

    def test_total_words(self):
        feats = self.fe.basic_features("hello world", "hello earth")
        # unique words: hello, world, earth = 3
        assert feats[5] == 3

    def test_first_word_same(self):
        feats = self.fe.token_features("how are you", "how is this")
        # first word same → feats[7] = 1
        assert feats[7] == 1

    def test_first_word_different(self):
        feats = self.fe.token_features("what is this", "how is this")
        # first word different → feats[7] = 0
        assert feats[7] == 0

    def test_last_word_same(self):
        feats = self.fe.token_features("hello world", "my world")
        # last word same → feats[6] = 1
        assert feats[6] == 1

    def test_empty_token_features(self):
        feats = self.fe.token_features("", "")
        assert feats == [0.0] * 8

    def test_empty_length_features(self):
        feats = self.fe.length_features("", "")
        assert feats == [0.0] * 3

    def test_feature_names_returns_list(self):
        names = self.fe.feature_names()
        assert isinstance(names, list)
        assert len(names) == 22
