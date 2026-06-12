"""
feature_engineering.py

Handcrafted NLP feature generation for QueryTwin AI.

Produces a fixed-size numeric vector for every (q1, q2) pair:

    ┌──────────────────────────────────────────────┐
    │  7  Basic features   (lengths, overlaps)     │
    │  8  Token features   (stopword ratios)       │
    │  3  Length features   (diffs, LCS ratio)      │
    │  4  Fuzzy features   (Levenshtein ratios)    │
    │ ─── ──────────────────────────────────────── │
    │ 22  Total handcrafted features               │
    └──────────────────────────────────────────────┘

All features are deterministic and require no fitted state,
so the class can be used identically during training and
inference.
"""

from typing import List

import distance
import numpy as np
from fuzzywuzzy import fuzz

from src.logger import get_logger
from src.preprocessing import preprocess_text

logger = get_logger(__name__)

# ============================================================
# NLTK STOPWORDS (with safe download)
# ============================================================

def _load_stopwords() -> set:
    """Load NLTK English stopwords, downloading if necessary."""
    try:
        from nltk.corpus import stopwords
        return set(stopwords.words("english"))
    except LookupError:
        import nltk
        nltk.download("stopwords", quiet=True)
        from nltk.corpus import stopwords
        return set(stopwords.words("english"))

STOP_WORDS: set = _load_stopwords()

# ============================================================
# CONSTANTS
# ============================================================

SAFE_DIV: float = 1e-6

# ============================================================
# FEATURE NAMES (for SHAP / explainability)
# ============================================================

HANDCRAFTED_FEATURE_NAMES: List[str] = [
    # Basic (7)
    "q1_char_length",
    "q2_char_length",
    "q1_word_count",
    "q2_word_count",
    "common_word_count",
    "total_unique_words",
    "common_word_ratio",
    # Token (8)
    "common_nonstop_min_ratio",
    "common_nonstop_max_ratio",
    "common_stop_min_ratio",
    "common_stop_max_ratio",
    "common_token_min_ratio",
    "common_token_max_ratio",
    "last_word_equal",
    "first_word_equal",
    # Length (3)
    "abs_token_diff",
    "avg_token_count",
    "lcs_char_ratio",
    # Fuzzy (4)
    "fuzz_qratio",
    "fuzz_partial_ratio",
    "fuzz_token_sort_ratio",
    "fuzz_token_set_ratio",
]

FREQUENCY_FEATURE_NAMES: List[str] = [
    "q1_frequency",
    "q2_frequency",
    "total_frequency",
]


# ============================================================
# FEATURE ENGINEER
# ============================================================

class FeatureEngineer:
    """
    Generates 22 handcrafted NLP features for a question pair.

    The class is **stateless** — safe to instantiate once and
    reuse across threads.
    """

    # --------------------------------------------------------
    # HELPERS
    # --------------------------------------------------------

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return text.split()

    @staticmethod
    def _safe_ratio(numerator: float, denominator: float) -> float:
        return numerator / (denominator + SAFE_DIV)

    # --------------------------------------------------------
    # BASIC FEATURES (7)
    # --------------------------------------------------------

    def basic_features(self, q1: str, q2: str) -> List[float]:
        """
        Character lengths, word counts, and common-word ratio.
        """
        w1 = set(q1.split())
        w2 = set(q2.split())
        common = len(w1 & w2)
        total = len(w1 | w2)

        return [
            len(q1),                                    # q1 char length
            len(q2),                                    # q2 char length
            len(q1.split()),                            # q1 word count
            len(q2.split()),                            # q2 word count
            common,                                     # common words
            total,                                      # total unique words
            round(self._safe_ratio(common, total), 4),  # common word ratio
        ]

    # --------------------------------------------------------
    # TOKEN FEATURES (8)
    # --------------------------------------------------------

    def token_features(self, q1: str, q2: str) -> List[float]:
        """
        Stopword / non-stopword overlap ratios and first/last
        word equality.
        """
        feats = [0.0] * 8

        t1 = self._tokenize(q1)
        t2 = self._tokenize(q2)

        if not t1 or not t2:
            return feats

        w1 = {w for w in t1 if w not in STOP_WORDS}
        w2 = {w for w in t2 if w not in STOP_WORDS}
        s1 = {w for w in t1 if w in STOP_WORDS}
        s2 = {w for w in t2 if w in STOP_WORDS}

        common_w = len(w1 & w2)
        common_s = len(s1 & s2)
        common_t = len(set(t1) & set(t2))

        feats[0] = self._safe_ratio(common_w, min(len(w1), len(w2)))
        feats[1] = self._safe_ratio(common_w, max(len(w1), len(w2)))
        feats[2] = self._safe_ratio(common_s, min(len(s1), len(s2)))
        feats[3] = self._safe_ratio(common_s, max(len(s1), len(s2)))
        feats[4] = self._safe_ratio(common_t, min(len(t1), len(t2)))
        feats[5] = self._safe_ratio(common_t, max(len(t1), len(t2)))
        feats[6] = int(t1[-1] == t2[-1])
        feats[7] = int(t1[0] == t2[0])

        return feats

    # --------------------------------------------------------
    # LENGTH FEATURES (3)
    # --------------------------------------------------------

    def length_features(self, q1: str, q2: str) -> List[float]:
        """
        Token-count difference, average, and longest common
        substring ratio.
        """
        feats = [0.0] * 3

        t1 = self._tokenize(q1)
        t2 = self._tokenize(q2)

        if not t1 or not t2:
            return feats

        feats[0] = abs(len(t1) - len(t2))
        feats[1] = (len(t1) + len(t2)) / 2.0

        lcs_set = list(distance.lcsubstrings(q1, q2))
        if lcs_set:
            feats[2] = self._safe_ratio(
                len(lcs_set[0]),
                min(len(q1), len(q2)),
            )

        return feats

    # --------------------------------------------------------
    # FUZZY FEATURES (4)
    # --------------------------------------------------------

    @staticmethod
    def fuzzy_features(q1: str, q2: str) -> List[float]:
        """Four Levenshtein-based fuzzy similarity scores."""
        return [
            fuzz.QRatio(q1, q2),
            fuzz.partial_ratio(q1, q2),
            fuzz.token_sort_ratio(q1, q2),
            fuzz.token_set_ratio(q1, q2),
        ]

    # --------------------------------------------------------
    # FEATURE NAMES
    # --------------------------------------------------------

    @staticmethod
    def feature_names() -> List[str]:
        """Return ordered list of all 22 feature names."""
        return list(HANDCRAFTED_FEATURE_NAMES)

    # --------------------------------------------------------
    # COMBINED VECTOR
    # --------------------------------------------------------

    def create_feature_vector(
        self, q1: str, q2: str
    ) -> np.ndarray:
        """
        Preprocess both questions and return a 22-d float32
        feature vector.
        """
        q1 = preprocess_text(q1)
        q2 = preprocess_text(q2)

        features: List[float] = []
        features.extend(self.basic_features(q1, q2))
        features.extend(self.token_features(q1, q2))
        features.extend(self.length_features(q1, q2))
        features.extend(self.fuzzy_features(q1, q2))

        return np.array(features, dtype=np.float32)


# ============================================================
# OPTIONAL: SENTENCE-BERT FEATURE EXTRACTOR
# ============================================================

class SBERTFeatureExtractor:
    """
    Compute semantic similarity metrics using a
    pre-trained Sentence-BERT model.

    This class is **optional** — it gracefully returns
    ``None`` when ``sentence-transformers`` is not installed.

    Features produced
    -----------------
    - Cosine similarity
    - Euclidean distance  (L2)
    - Manhattan distance  (L1)
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = None
        self.model_name = model_name
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            logger.info("SBERT model loaded: %s", model_name)
        except ImportError:
            logger.info(
                "sentence-transformers not installed — "
                "SBERT features disabled"
            )

    @property
    def is_available(self) -> bool:
        return self.model is not None

    def compute_similarity(
        self, q1: str, q2: str
    ) -> dict | None:
        """
        Return a dict of similarity metrics, or ``None``
        if the model is unavailable.
        """
        if self.model is None:
            return None

        embeddings = self.model.encode(
            [q1, q2], convert_to_numpy=True
        )
        e1, e2 = embeddings[0], embeddings[1]

        cos_sim = float(
            np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + SAFE_DIV)
        )
        euclidean = float(np.linalg.norm(e1 - e2))
        manhattan = float(np.sum(np.abs(e1 - e2)))

        return {
            "cosine_similarity": round(cos_sim, 4),
            "euclidean_distance": round(euclidean, 4),
            "manhattan_distance": round(manhattan, 4),
        }


# ============================================================
# GLOBAL INSTANCES
# ============================================================

feature_engineer = FeatureEngineer()


# ============================================================
# CONVENIENCE WRAPPER
# ============================================================

def create_feature_vector(q1: str, q2: str) -> np.ndarray:
    """Module-level shortcut for ``FeatureEngineer.create_feature_vector``."""
    return feature_engineer.create_feature_vector(q1, q2)


# ============================================================
# SELF-TEST
# ============================================================

if __name__ == "__main__":
    q1 = "How can I learn machine learning?"
    q2 = "What is the best way to learn machine learning?"

    vec = create_feature_vector(q1, q2)

    logger.info("Feature vector (%d dims):", len(vec))
    for name, val in zip(HANDCRAFTED_FEATURE_NAMES, vec):
        logger.info("  %-30s = %.4f", name, val)

    # Optional SBERT test
    sbert = SBERTFeatureExtractor()
    if sbert.is_available:
        sim = sbert.compute_similarity(q1, q2)
        logger.info("SBERT similarity: %s", sim)
