"""Tests for the inverted index."""

import numpy as np
import pytest

from sns.index import _InvertedIndex


class TestInvertedIndexBuild:

    def test_freeze_creates_numpy_arrays(self):
        idx = _InvertedIndex(n_min=3, n_max=5)
        idx.add_word("купить")
        idx.add_word("прибор")
        idx.freeze()
        assert idx._frozen
        for gram, arr in idx._index_frozen.items():
            assert isinstance(arr, np.ndarray)
            assert arr.dtype == np.int32

    def test_csc_matrix_built(self):
        idx = _InvertedIndex(n_min=3, n_max=5)
        idx.add_word("купить")
        idx.add_word("прибор")
        idx.freeze()
        assert idx._csc is not None
        assert idx._csc.shape[0] == 2  # 2 words

    def test_build_index_cleared_after_freeze(self):
        idx = _InvertedIndex(n_min=3, n_max=5)
        idx.add_word("купить")
        idx.freeze()
        assert len(idx._build_index) == 0

    def test_vocab_size_increments(self):
        idx = _InvertedIndex(n_min=3, n_max=5)
        assert idx.vocab_size == 0
        idx.add_word("one")
        assert idx.vocab_size == 1
        idx.add_word("two")
        assert idx.vocab_size == 2

    def test_word_by_id_roundtrip(self):
        idx = _InvertedIndex(n_min=3, n_max=5)
        idx.add_word("купить")
        idx.add_word("прибор")
        assert idx.word_by_id(0) == "купить"
        assert idx.word_by_id(1) == "прибор"

    def test_ngram_count_for_short_word(self):
        idx = _InvertedIndex(n_min=3, n_max=5)
        idx.add_word("да")
        assert idx.ngram_count["да"] == 1

    def test_ngram_count_for_normal_word(self):
        idx = _InvertedIndex(n_min=3, n_max=5)
        idx.add_word("прибор")
        # "прибор" (6 chars): 3-grams: 4, 4-grams: 3, 5-grams: 2 = 9
        assert idx.ngram_count["прибор"] == 9

    def test_auto_freeze_on_index_access(self):
        idx = _InvertedIndex(n_min=3, n_max=5)
        idx.add_word("test")
        assert not idx._frozen
        _ = idx.index  # should auto-freeze
        assert idx._frozen

    def test_word_len_proxy(self):
        idx = _InvertedIndex(n_min=3, n_max=5)
        idx.add_word("купить")
        assert idx.word_len["купить"] == 6

    def test_word_ids_proxy(self):
        idx = _InvertedIndex(n_min=3, n_max=5)
        idx.add_word("купить", word_id=99)
        assert idx.word_ids["купить"] == 99
        assert "купить" in idx.word_ids

    def test_build_from_vocabulary_with_ids(self):
        idx = _InvertedIndex(n_min=3, n_max=5)
        idx.build_from_vocabulary(
            ["купить", "прибор"],
            word_ids={"купить": 1, "прибор": 2},
        )
        assert idx.word_ids["купить"] == 1
        assert idx.word_ids["прибор"] == 2
