"""Tests for Saccadic N-gram Segmenter (SNS).

Tests:
1. Inverted index (_InvertedIndex)
2. Edit distance
3. Clean segmentation (no typos)
4. Segmentation with typos
5. Vector-of-vectors output (SegmentSlot)
6. Config
7. Edge cases
"""

import pytest

from sns import SaccadicSegmenter, SNSConfig, SegmentSlot
from sns.index import _InvertedIndex
from sns.segmenter import (
    _activate_candidates,
    _forward_saccade,
    _backward_saccade,
    _fill_gaps,
    _edit_distance,
)


# ---- Fixtures ----

RU_VOCAB = [
    "купить", "купол", "купе", "купец", "куплет",
    "прибор", "пример", "природа", "привет", "приём",
    "хороший", "хорошо", "хор",
    "новый", "новость", "нова",
    "слово", "словарь",
    "быстро", "быстрый",
    "программа", "программист", "программирование",
    "работа", "работать",
    "компьютер", "компания",
    "сегодня", "завтра", "вчера",
    "большой", "маленький",
    "делать", "сделать",
    "можно", "нужно",
    "человек", "люди",
    "время", "место",
    "дом", "домой",
]

EN_VOCAB = [
    "the", "quick", "brown", "fox", "jumps", "over",
    "lazy", "dog", "hello", "world", "good", "morning",
    "computer", "science", "program", "language", "python",
    "algorithm", "function", "variable", "memory", "system",
    "neural", "network", "machine", "learning", "data",
    "structure", "search", "binary", "tree", "graph",
    "running", "jumping", "coding", "testing", "reading",
    "beautiful", "wonderful", "terrible", "incredible",
]


@pytest.fixture
def ru_segmenter():
    return SaccadicSegmenter.from_vocabulary(RU_VOCAB)


@pytest.fixture
def en_segmenter():
    return SaccadicSegmenter.from_vocabulary(EN_VOCAB)


# =================================================================
# 1. Inverted Index
# =================================================================

class TestInvertedIndex:

    def test_build_from_vocabulary(self):
        idx = _InvertedIndex(n_min=3, n_max=5)
        idx.build_from_vocabulary(["купить", "прибор"])
        assert idx.vocab_size == 2
        assert idx.num_ngrams > 0

    def test_ngram_extraction_offsets(self):
        idx = _InvertedIndex(n_min=3, n_max=3)
        idx.add_word("кот")
        assert "кот" in idx.index
        entries = idx.index["кот"]  # numpy array of (internal_id, offset)
        assert any(idx.word_by_id(int(row[0])) == "кот" and int(row[1]) == 0
                   for row in entries)

    def test_short_word_indexed_whole(self):
        idx = _InvertedIndex(n_min=3, n_max=5)
        idx.add_word("в")
        assert "в" in idx.index
        assert idx.ngram_count["в"] == 1

    def test_deduplication(self):
        idx = _InvertedIndex(n_min=3, n_max=5)
        idx.add_word("купить")
        idx.add_word("купить")
        assert idx.vocab_size == 1

    def test_word_id_tracking(self):
        idx = _InvertedIndex(n_min=3, n_max=5)
        idx.add_word("купить", word_id=42)
        assert idx.word_ids["купить"] == 42

    def test_case_normalization(self):
        idx = _InvertedIndex(n_min=3, n_max=5)
        idx.add_word("Купить")
        assert "купить" in idx.ngram_count
        assert idx.vocab_size == 1


# =================================================================
# 2. Edit Distance
# =================================================================

class TestEditDistance:

    def test_identical(self):
        assert _edit_distance("кот", "кот") == 0

    def test_substitution(self):
        assert _edit_distance("кот", "кит") == 1

    def test_insertion(self):
        assert _edit_distance("кот", "крот") == 1

    def test_deletion(self):
        assert _edit_distance("крот", "кот") == 1

    def test_empty(self):
        assert _edit_distance("", "кот") == 3
        assert _edit_distance("кот", "") == 3


# =================================================================
# 3. Clean Segmentation
# =================================================================

class TestCleanSegmentation:

    def test_two_russian_words(self, ru_segmenter):
        words = ru_segmenter.segment_to_words("купитьприбор")
        assert words == ["купить", "прибор"]

    def test_three_russian_words(self, ru_segmenter):
        words = ru_segmenter.segment_to_words("купитьхорошийприбор")
        assert words == ["купить", "хороший", "прибор"]

    def test_english_concatenated(self, en_segmenter):
        words = en_segmenter.segment_to_words("machinelearningalgorithm")
        assert words == ["machine", "learning", "algorithm"]

    def test_scores_are_max_for_clean(self, ru_segmenter):
        """Clean words should have maximum score (recall=1.0, scaled by log2(ngrams+1))."""
        slots = ru_segmenter.segment("купитьприбор")
        for slot in slots:
            if not slot.is_unk:
                assert slot.candidates[0][1] > 0.5, \
                    f"Score too low for '{slot.best}': {slot.candidates[0][1]}"

    def test_segment_coverage(self, ru_segmenter):
        text = "купитьприбор"
        slots = ru_segmenter.segment(text)
        assert slots[0].start == 0
        assert slots[-1].end == len(text)
        for i in range(len(slots) - 1):
            assert slots[i].end == slots[i + 1].start

    def test_english_three_words(self, en_segmenter):
        words = en_segmenter.segment_to_words("neuralnetworkalgorithm")
        assert words == ["neural", "network", "algorithm"]

    def test_short_word_coverage_penalty(self):
        """Short word should NOT get score=1.0 when span is longer."""
        vocab = ["маш", "машина", "машинный", "машинное", "обучение"]
        seg = SaccadicSegmenter.from_vocabulary(vocab)
        result = seg.segment_scored("машинноеобучение")
        for span, cands in result:
            cand_dict = dict(cands)
            if "маш" in cand_dict:
                assert cand_dict["маш"] < 0.5, (
                    f"Short word 'маш' got score={cand_dict['маш']:.3f} "
                    f"in span '{span}' (len={len(span)}), expected < 0.5"
                )
                if "машинное" in cand_dict:
                    assert cand_dict["машинное"] > cand_dict["маш"]
                break


# =================================================================
# 4. Segmentation with Typos
# =================================================================

class TestTypoSegmentation:

    def test_substitution_preserves_recognition(self, en_segmenter):
        words = en_segmenter.segment_to_words("computersciense")
        assert "computer" in words

    def test_unknown_insertion(self, en_segmenter):
        words = en_segmenter.segment_to_words("neuralxyznetwork")
        assert "neural" in words
        assert "network" in words
        assert any("<" in w for w in words)


# =================================================================
# 5. Vector-of-Vectors Output (SegmentSlot)
# =================================================================

class TestVectorOfVectors:

    def test_segment_returns_segment_slots(self, ru_segmenter):
        slots = ru_segmenter.segment("купитьприбор")
        assert len(slots) >= 2
        for slot in slots:
            assert isinstance(slot, SegmentSlot)

    def test_segment_candidates_returns_span_and_words(self, ru_segmenter):
        result = ru_segmenter.segment_candidates("купитьприбор")
        assert isinstance(result, list)
        for span, word_list in result:
            assert isinstance(span, str)
            assert isinstance(word_list, list)
            for w in word_list:
                assert isinstance(w, str)

    def test_segment_candidates_spans(self, ru_segmenter):
        result = ru_segmenter.segment_candidates("купитьприбор")
        spans = [span for span, _ in result]
        assert "".join(spans) == "купитьприбор"

    def test_segment_scored_returns_span_and_scores(self, ru_segmenter):
        result = ru_segmenter.segment_scored("купитьприбор")
        assert isinstance(result, list)
        for span, scored_list in result:
            assert isinstance(span, str)
            assert isinstance(scored_list, list)
            for item in scored_list:
                assert len(item) == 2
                assert isinstance(item[0], str)
                assert isinstance(item[1], float)

    def test_candidates_sorted_by_score_desc(self, ru_segmenter):
        result = ru_segmenter.segment_scored("купитьприбор")
        for _, scored_list in result:
            scores = [s for _, s in scored_list]
            assert scores == sorted(scores, reverse=True)

    def test_segment_slot_words_property(self, ru_segmenter):
        slots = ru_segmenter.segment("купитьприбор")
        for slot in slots:
            if not slot.is_unk:
                assert isinstance(slot.words, list)
                assert all(isinstance(w, str) for w in slot.words)
                assert len(slot.words) >= 1

    def test_segment_slot_best_property(self, ru_segmenter):
        slots = ru_segmenter.segment("купитьприбор")
        for slot in slots:
            if not slot.is_unk:
                assert isinstance(slot.best, str)
                assert slot.best == slot.words[0]

    def test_multiple_candidates_for_ambiguous_prefix(self, ru_segmenter):
        """Words sharing prefixes (куп*) may produce multiple candidates."""
        result = ru_segmenter.segment_candidates("купитьприбор")
        assert len(result) >= 1
        _, words = result[0]
        assert len(words) >= 1

    def test_segment_candidates_matches_segment_words(self, ru_segmenter):
        text = "купитьприбор"
        slots = ru_segmenter.segment(text)
        candidates = ru_segmenter.segment_candidates(text)
        assert len(slots) == len(candidates)
        for slot, (span, cand_list) in zip(slots, candidates):
            assert slot.words == cand_list
            assert span == text[slot.start:slot.end]

    def test_segment_softmax_returns_span_and_probabilities(self, ru_segmenter):
        result = ru_segmenter.segment_softmax("купитьприбор")
        assert len(result) == 2
        for span, slot_probs in result:
            assert isinstance(span, str)
            probs = [p for _, p, _ in slot_probs]
            assert all(0 <= p <= 1 for p in probs)
            assert sum(probs) == pytest.approx(1.0)

    def test_segment_softmax_spans_cover_input(self, ru_segmenter):
        result = ru_segmenter.segment_softmax("купитьприбор")
        spans = [span for span, _ in result]
        assert "".join(spans) == "купитьприбор"

    def test_segment_softmax_has_is_unk_flag(self, ru_segmenter):
        result = ru_segmenter.segment_softmax("купитьприбор")
        for _, slot_probs in result:
            for word, prob, is_unk in slot_probs:
                assert isinstance(is_unk, bool)
                assert is_unk is False

    def test_segment_softmax_unk_flag_true(self, ru_segmenter):
        """UNK slots have is_unk=True, P=1.0, and span = raw text."""
        result = ru_segmenter.segment_softmax("хзчтозатекст")
        unk_slots = [(span, probs) for span, probs in result if probs[0][2] is True]
        assert len(unk_slots) > 0
        for span, probs in unk_slots:
            assert len(probs) == 1
            assert probs[0][0] == span
            assert probs[0][1] == pytest.approx(1.0)

    def test_segment_softmax_sorted_desc(self, ru_segmenter):
        result = ru_segmenter.segment_softmax("купитьприбор")
        for _, slot_probs in result:
            probs = [p for _, p, _ in slot_probs]
            assert probs == sorted(probs, reverse=True)

    def test_segment_softmax_temperature(self, ru_segmenter):
        sharp = ru_segmenter.segment_softmax("купитьприбор", temperature=0.1)
        flat = ru_segmenter.segment_softmax("купитьприбор", temperature=5.0)
        assert sharp[0][1][0][1] > flat[0][1][0][1]

    def test_segment_softmax_words_match_scored(self, ru_segmenter):
        softmax = ru_segmenter.segment_softmax("купитьприбор")
        scored = ru_segmenter.segment_scored("купитьприбор")
        for (sm_span, sm_probs), (sc_span, sc_cands) in zip(softmax, scored):
            assert sm_span == sc_span
            sm_words = {w for w, _, _ in sm_probs}
            sc_words = {w for w, _ in sc_cands}
            assert sm_words == sc_words


# =================================================================
# 6. Config
# =================================================================

class TestConfig:

    def test_default_config(self):
        cfg = SNSConfig()
        assert cfg.n_min == 3
        assert cfg.n_max == 5
        assert 0 < cfg.theta_min < 1
        assert 0 < cfg.lam < 1

    def test_custom_config(self):
        cfg = SNSConfig(n_min=2, n_max=4, theta_min=0.25, lam=0.3)
        seg = SaccadicSegmenter.from_vocabulary(RU_VOCAB, config=cfg)
        assert seg.config.n_min == 2
        assert seg.config.theta_min == 0.25

    def test_lambda_zero_is_greedy(self):
        cfg = SNSConfig(lam=0.0)
        seg = SaccadicSegmenter.from_vocabulary(RU_VOCAB, config=cfg)
        words = seg.segment_to_words("купитьприбор")
        assert "купить" in words


# =================================================================
# 7. Edge Cases
# =================================================================

class TestEdgeCases:

    def test_empty_string(self, ru_segmenter):
        slots = ru_segmenter.segment("")
        assert slots == []

    def test_single_known_word(self, ru_segmenter):
        words = ru_segmenter.segment_to_words("прибор")
        assert words == ["прибор"]

    def test_all_unknown(self, ru_segmenter):
        slots = ru_segmenter.segment("хзчтозатекст")
        assert any(slot.is_unk for slot in slots)

    def test_case_insensitive(self, ru_segmenter):
        words = ru_segmenter.segment_to_words("КупитьПрибор")
        assert words == ["купить", "прибор"]

    def test_vocab_size(self, ru_segmenter):
        assert ru_segmenter.vocab_size == len(RU_VOCAB)
