"""
preprocessing.py

Text preprocessing pipeline for QueryTwin AI.

Applies a deterministic chain of transformations that
normalise raw question text before feature extraction:

    lowercase → HTML strip → symbol replace → contraction
    expand → number normalise → special-char remove → whitespace collapse
"""

import re
from typing import Optional

from bs4 import BeautifulSoup

from src.logger import get_logger

logger = get_logger(__name__)

# ============================================================
# CONTRACTION MAPPING
# ============================================================

CONTRACTIONS: dict[str, str] = {
    "ain't": "am not",
    "aren't": "are not",
    "can't": "cannot",
    "can't've": "cannot have",
    "'cause": "because",
    "could've": "could have",
    "couldn't": "could not",
    "didn't": "did not",
    "doesn't": "does not",
    "don't": "do not",
    "hadn't": "had not",
    "hasn't": "has not",
    "haven't": "have not",
    "he'd": "he would",
    "he'll": "he will",
    "he's": "he is",
    "how'd": "how did",
    "how'll": "how will",
    "i'd": "i would",
    "i'll": "i will",
    "i'm": "i am",
    "i've": "i have",
    "isn't": "is not",
    "it'd": "it would",
    "it'll": "it will",
    "it's": "it is",
    "let's": "let us",
    "ma'am": "madam",
    "mayn't": "may not",
    "might've": "might have",
    "mightn't": "might not",
    "must've": "must have",
    "mustn't": "must not",
    "needn't": "need not",
    "shan't": "shall not",
    "she'd": "she would",
    "she'll": "she will",
    "she's": "she is",
    "should've": "should have",
    "shouldn't": "should not",
    "that's": "that is",
    "there's": "there is",
    "they'd": "they would",
    "they'll": "they will",
    "they're": "they are",
    "they've": "they have",
    "wasn't": "was not",
    "we'd": "we would",
    "we'll": "we will",
    "we're": "we are",
    "we've": "we have",
    "weren't": "were not",
    "what's": "what is",
    "when's": "when is",
    "where's": "where is",
    "who's": "who is",
    "won't": "will not",
    "wouldn't": "would not",
    "you'd": "you would",
    "you'll": "you will",
    "you're": "you are",
    "you've": "you have",
}

# ============================================================
# SYMBOL REPLACEMENTS
# ============================================================

SYMBOL_REPLACEMENTS: dict[str, str] = {
    "%": " percent ",
    "$": " dollar ",
    "₹": " rupee ",
    "€": " euro ",
    "£": " pound ",
    "@": " at ",
    "&": " and ",
    "#": " hash ",
    "+": " plus ",
}

# ============================================================
# COMPILED REGEX PATTERNS (compiled once for speed)
# ============================================================

_RE_BILLIONS = re.compile(r"([0-9]+)000000000")
_RE_MILLIONS = re.compile(r"([0-9]+)000000")
_RE_THOUSANDS = re.compile(r"([0-9]+)000")
_RE_NON_ALNUM = re.compile(r"[^a-zA-Z0-9\s]")
_RE_MULTI_SPACE = re.compile(r"\s+")


# ============================================================
# PREPROCESSOR CLASS
# ============================================================

class TextPreprocessor:
    """
    Stateless text cleaning engine.

    Every public method is a pure function (text in → text out)
    so the class is safe for concurrent use.
    """

    # --------------------------------------------------------
    # CONTRACTION EXPANSION
    # --------------------------------------------------------

    @staticmethod
    def expand_contractions(text: str) -> str:
        """Replace English contractions with full forms."""
        tokens = text.split()
        expanded = [
            CONTRACTIONS.get(tok.lower(), tok)
            for tok in tokens
        ]
        return " ".join(expanded)

    # --------------------------------------------------------
    # SYMBOL REPLACEMENT
    # --------------------------------------------------------

    @staticmethod
    def replace_symbols(text: str) -> str:
        """Map currency / math symbols to English words."""
        for symbol, word in SYMBOL_REPLACEMENTS.items():
            text = text.replace(symbol, word)
        return text

    # --------------------------------------------------------
    # HTML REMOVAL
    # --------------------------------------------------------

    @staticmethod
    def remove_html(text: str) -> str:
        """Strip HTML tags via BeautifulSoup."""
        return BeautifulSoup(
            text, "html.parser"
        ).get_text(separator=" ")

    # --------------------------------------------------------
    # NUMBER NORMALISATION
    # --------------------------------------------------------

    @staticmethod
    def normalize_numbers(text: str) -> str:
        """Shorten large round numbers: 1000000 → 1m."""
        text = text.replace(",", "")
        text = _RE_BILLIONS.sub(r"\1b", text)
        text = _RE_MILLIONS.sub(r"\1m", text)
        text = _RE_THOUSANDS.sub(r"\1k", text)
        return text

    # --------------------------------------------------------
    # SPECIAL CHARACTER REMOVAL
    # --------------------------------------------------------

    @staticmethod
    def remove_special_characters(text: str) -> str:
        """Keep only letters, digits, and whitespace."""
        return _RE_NON_ALNUM.sub(" ", text)

    # --------------------------------------------------------
    # WHITESPACE NORMALISATION
    # --------------------------------------------------------

    @staticmethod
    def remove_extra_spaces(text: str) -> str:
        """Collapse runs of whitespace to a single space."""
        return _RE_MULTI_SPACE.sub(" ", text).strip()

    # --------------------------------------------------------
    # FULL PIPELINE
    # --------------------------------------------------------

    def preprocess_text(self, text: Optional[str]) -> str:
        """
        Run the complete preprocessing chain.

        Order
        -----
        1. Lowercase
        2. HTML removal
        3. Dataset-artifact removal ([math])
        4. Symbol → word replacement
        5. Contraction expansion
        6. Number normalisation
        7. Special character removal
        8. Whitespace normalisation
        """
        if text is None:
            return ""

        text = str(text).lower().strip()
        text = self.remove_html(text)
        text = text.replace("[math]", " ")
        text = self.replace_symbols(text)
        text = self.expand_contractions(text)
        text = self.normalize_numbers(text)
        text = self.remove_special_characters(text)
        text = self.remove_extra_spaces(text)
        return text


# ============================================================
# GLOBAL SINGLETON
# ============================================================

preprocessor = TextPreprocessor()


# ============================================================
# CONVENIENCE FUNCTION
# ============================================================

def preprocess_text(text: Optional[str]) -> str:
    """
    Module-level shortcut.

    Usage::

        from src.preprocessing import preprocess_text
        clean = preprocess_text("What's $100 in ₹?")
    """
    return preprocessor.preprocess_text(text)


# ============================================================
# SELF-TEST
# ============================================================

if __name__ == "__main__":
    samples = [
        "What's the best way to earn $1000000 online?",
        "<p>Hello World!</p>",
        "I can't understand Machine Learning.",
        "India's population is 1400000000.",
        "How do I score 95% in exams?",
        None,
        "",
    ]

    logger.info("Running preprocessing self-test")
    for sample in samples:
        logger.info("Original : %s", sample)
        logger.info("Cleaned  : %s", preprocess_text(sample))
        logger.info("-" * 50)
