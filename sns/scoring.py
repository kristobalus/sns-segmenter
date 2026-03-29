"""Scoring functions for SNS."""

from __future__ import annotations


def _coverage_score(recall: float, word_len: int, span_len: int) -> float:
    """Coverage-adjusted recall: how well does the word explain the span?

    output = recall * coverage, where coverage = min(word_len, span_len) / span_len.

    Two independent questions combined multiplicatively:
      - recall: what fraction of the word's n-grams matched? (word-side quality)
      - coverage: what fraction of the span does the word cover? (span-side completeness)

    Example (span "машинное", 8 chars):
      "маш"      -> recall=1.00 * 3/8 = 0.375  (short word, low coverage)
      "машина"   -> recall=0.67 * 6/8 = 0.500  (partial match, good coverage)
      "машинный" -> recall=0.60 * 8/8 = 0.600  (best overall explanation)
    """
    if span_len <= 0:
        return 0.0
    coverage = min(word_len, span_len) / span_len
    return recall * coverage
