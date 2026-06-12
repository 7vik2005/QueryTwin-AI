"""
test_preprocessing.py

Unit tests for the text preprocessing pipeline.
"""

import pytest
from src.preprocessing import TextPreprocessor, preprocess_text


class TestPreprocessText:
    """Tests for the module-level convenience function."""

    def test_lowercase(self):
        assert preprocess_text("HELLO WORLD") == "hello world"

    def test_html_removal(self):
        assert preprocess_text("<p>Hello</p>") == "hello"

    def test_nested_html(self):
        result = preprocess_text("<div><b>Test</b></div>")
        assert "<" not in result
        assert "test" in result

    def test_contraction_expansion(self):
        result = preprocess_text("I can't do this")
        assert "cannot" in result
        assert "'" not in result

    def test_multiple_contractions(self):
        result = preprocess_text("I'm sure they're fine")
        assert "i am" in result
        assert "they are" in result

    def test_dollar_symbol(self):
        result = preprocess_text("$100")
        assert "dollar" in result

    def test_percent_symbol(self):
        result = preprocess_text("50%")
        assert "percent" in result

    def test_rupee_symbol(self):
        result = preprocess_text("₹500")
        assert "rupee" in result

    def test_number_millions(self):
        result = preprocess_text("1000000")
        assert "1m" in result

    def test_number_billions(self):
        result = preprocess_text("5000000000")
        assert "5b" in result

    def test_number_thousands(self):
        result = preprocess_text("5000")
        assert "5k" in result

    def test_none_input(self):
        assert preprocess_text(None) == ""

    def test_empty_string(self):
        assert preprocess_text("") == ""

    def test_whitespace_only(self):
        assert preprocess_text("   ") == ""

    def test_special_characters_removed(self):
        result = preprocess_text("hello!@world")
        assert "!" not in result
        assert "hello" in result
        assert "world" in result

    def test_multiple_spaces_collapsed(self):
        result = preprocess_text("hello    world")
        assert "  " not in result
        assert result == "hello world"

    def test_math_artifact_removed(self):
        result = preprocess_text("[math] x + y [math]")
        assert "[math]" not in result

    def test_numeric_input(self):
        result = preprocess_text(12345)
        assert "12345" in result or "12k" in result

    def test_idempotent(self):
        text = "hello world 42"
        assert preprocess_text(preprocess_text(text)) == preprocess_text(text)


class TestTextPreprocessorMethods:
    """Tests for individual methods of TextPreprocessor."""

    def setup_method(self):
        self.pp = TextPreprocessor()

    def test_expand_contractions(self):
        assert "cannot" in self.pp.expand_contractions("can't do it")

    def test_replace_symbols(self):
        assert "dollar" in self.pp.replace_symbols("$")

    def test_remove_html(self):
        assert "hello" == self.pp.remove_html("<b>hello</b>").strip()

    def test_normalize_numbers(self):
        assert "1m" in self.pp.normalize_numbers("1000000")

    def test_remove_special_characters(self):
        result = self.pp.remove_special_characters("a!b@c")
        assert "!" not in result
        assert "@" not in result

    def test_remove_extra_spaces(self):
        assert self.pp.remove_extra_spaces("a  b   c") == "a b c"
