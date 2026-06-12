"""
conftest.py

Shared pytest fixtures for QueryTwin AI test suite.
"""

import sys
from pathlib import Path

import pytest

# ============================================================
# ENSURE PROJECT ROOT IS ON sys.path
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def sample_question_pair():
    """Return a canonical duplicate question pair."""
    return (
        "How can I learn machine learning?",
        "What is the best way to learn machine learning?",
    )


@pytest.fixture
def identical_question_pair():
    """Return identical questions."""
    return (
        "What is artificial intelligence?",
        "What is artificial intelligence?",
    )


@pytest.fixture
def unrelated_question_pair():
    """Return clearly unrelated questions."""
    return (
        "What is the capital of France?",
        "How to cook pasta at home?",
    )


@pytest.fixture
def empty_question_pair():
    """Return empty strings."""
    return ("", "")
