"""Tests for scoring functions."""

import pytest
from sns.scoring import _coverage_score


class TestCoverageScore:

    def test_exact_match(self):
        """Word length == span length, recall=1.0 -> score=1.0."""
        assert _coverage_score(1.0, 6, 6) == pytest.approx(1.0)

    def test_short_word_in_long_span(self):
        """Short word in long span gets penalized by coverage."""
        score = _coverage_score(1.0, 3, 8)
        assert score == pytest.approx(3 / 8)

    def test_partial_recall(self):
        """recall < 1.0, full coverage."""
        score = _coverage_score(0.5, 6, 6)
        assert score == pytest.approx(0.5)

    def test_zero_span(self):
        """Zero-length span -> 0."""
        assert _coverage_score(1.0, 5, 0) == 0.0

    def test_word_longer_than_span(self):
        """Word longer than span -> coverage capped at 1.0."""
        score = _coverage_score(1.0, 10, 5)
        assert score == pytest.approx(1.0)

    def test_combined(self):
        """recall=0.67, word_len=6, span_len=8 -> 0.67 * 6/8."""
        score = _coverage_score(0.67, 6, 8)
        assert score == pytest.approx(0.67 * 6 / 8)
