"""Saccadic N-gram Segmenter (SNS) -- main segmenter class and pipeline functions.

Bio-inspired word segmentation algorithm for continuous text.
Mimics saccadic reading: forward jumps + backward regressions.

Key principle: the segmenter NEVER picks a single winner.
Each output slot holds ALL surviving candidates sorted by score.
Output is a vector of vectors: [ [(w1, s1), ...], [(w2, s2), ...], ... ]

Algorithm:
  Phase 0: Build inverted n-gram index (offline)
  Phase 1: Candidate activation via positional voting
  Phase 2: Forward saccade (greedy segmentation + parafoveal preview)
  Phase 3: Backward saccade (regression and boundary correction)
  Phase 4: Gap filling (fuzzy match / UNK)
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Optional, Sequence

import numpy as np

from .config import SNSConfig
from .types import SegmentSlot, _Candidate
from .index import _InvertedIndex
from .scoring import _coverage_score
from ._normalize import _normalize


# ---- Helper: morpho dicts ----


def _morpho_dicts(
    candidates_at_pos: list,  # list[_Candidate]
    index: _InvertedIndex,
) -> tuple[Optional[dict[str, str]], Optional[dict[str, str]]]:
    """Extract lemma/grammeme dicts for candidates (if morpho data available)."""
    if not index.word_lemma:
        return None, None
    lemmas: dict[str, str] = {}
    grams: dict[str, str] = {}
    for c in candidates_at_pos:
        if c.word in index.word_lemma:
            lemmas[c.word] = index.word_lemma[c.word]
        if c.word in index.word_gram:
            grams[c.word] = index.word_gram[c.word]
    return (lemmas or None), (grams or None)


# ---- Phase 1: Candidate Activation ----


def _activate_candidates(
    text: str,
    index: _InvertedIndex,
    config: SNSConfig,
) -> list[list[_Candidate]]:
    """Phase 1: activate candidates via positional voting (vectorized).

    For each position j in the string, extract n-grams, look them up in
    the inverted index, compute the implied word start position, and
    accumulate votes.

    # O(N * delta_n * k_avg) where k_avg = avg posting list length
    """
    text_lower = _normalize(text)
    N = len(text_lower)
    frozen = index.index  # triggers auto-freeze, caches reference
    V = index.vocab_size

    wlen_np = index._wlen_np    # shape (V,), precomputed at freeze()
    ngcnt_np = index._ngcnt_np  # shape (V,), precomputed at freeze()
    posting_cap = config.posting_cap  # 0 = no cap

    # Phase A: Collect all valid (start, iid) pairs
    all_starts_chunks: list[np.ndarray] = []
    all_iids_chunks: list[np.ndarray] = []

    for n in range(index.n_min, index.n_max + 1):
        for j in range(N - n + 1):
            gram = text_lower[j:j + n]
            posting = frozen.get(gram)
            if posting is None:
                continue
            if posting_cap > 0 and len(posting) > posting_cap:
                continue
            iids = posting[:, 0]
            offsets = posting[:, 1]
            starts = j - offsets
            word_lens = wlen_np[iids]
            ends = starts + word_lens

            valid = (starts >= 0) & (ends <= N)
            if valid.any():
                all_starts_chunks.append(starts[valid])
                all_iids_chunks.append(iids[valid])

    if not all_starts_chunks:
        return [[] for _ in range(N)]

    # Phase B: Aggregate votes via unique-key counting
    all_starts = np.concatenate(all_starts_chunks)
    all_iids = np.concatenate(all_iids_chunks)

    keys = all_starts.astype(np.int64) * V + all_iids.astype(np.int64)
    unique_keys, vote_counts = np.unique(keys, return_counts=True)

    u_starts = (unique_keys // V).astype(np.int32)
    u_iids = (unique_keys % V).astype(np.int32)
    votes = vote_counts.astype(np.float64)

    # Phase C: Vectorized scoring and filtering
    ng_counts = ngcnt_np[u_iids]
    recalls = votes / ng_counts.astype(np.float64)

    log2_ng = np.log2(ng_counts.astype(np.float64) + 1)
    scores = recalls * log2_ng

    # Short-word score cap: for words with < 5 n-grams
    short_mask = ng_counts < 5
    if short_mask.any():
        short_cap = np.minimum(1.0, 0.6 + 0.08 * ng_counts[short_mask].astype(np.float64))
        scores[short_mask] *= short_cap

    # Adaptive threshold: stricter for short words
    w_lens = wlen_np[u_iids]
    thresholds = np.where(
        w_lens <= config.short_len,
        config.theta_short,
        config.theta_min,
    )
    above = scores >= thresholds

    s_starts = u_starts[above]
    s_iids = u_iids[above]
    s_scores = scores[above]
    s_recalls = recalls[above]
    s_wlens = w_lens[above]

    # Build candidate lists, grouped by start position
    candidates: list[list[_Candidate]] = [[] for _ in range(N)]

    if len(s_starts) == 0:
        return candidates

    order = np.lexsort((-s_scores, s_starts))
    s_starts = s_starts[order]
    s_iids = s_iids[order]
    s_scores = s_scores[order]
    s_recalls = s_recalls[order]
    s_wlens = s_wlens[order]

    words_list = index._words
    wids_list = index._wids
    prev_start = -1
    cur_list: list[_Candidate] = []

    for k in range(len(s_starts)):
        i = int(s_starts[k])
        if i != prev_start:
            if prev_start >= 0:
                candidates[prev_start] = cur_list
            cur_list = []
            prev_start = i
        iid = int(s_iids[k])
        wid_val = wids_list[iid]
        cur_list.append(_Candidate(
            word=words_list[iid],
            score=float(s_scores[k]),
            recall=float(s_recalls[k]),
            start=i,
            end=i + int(s_wlens[k]),
            word_id=wid_val if wid_val >= 0 else None,
        ))

    if prev_start >= 0:
        candidates[prev_start] = cur_list

    return candidates


def _activate_candidates_csr(
    text: str,
    index: _InvertedIndex,
    config: SNSConfig,
) -> list[list[_Candidate]]:
    """Phase 1 via CSC column slicing + filtered posting-list iteration.

    Two-stage hybrid approach:
      Stage 1: CSC column slicing to compute per-word vote counts.
      Stage 2: Text-side posting-list iteration filtered to candidate iids.

    The output is identical to _activate_candidates.
    """
    text_lower = _normalize(text)
    N = len(text_lower)

    if index._csc is None:
        return _activate_candidates(text, index, config)

    frozen = index.index
    wlen_np = index._wlen_np
    ngcnt_np = index._ngcnt_np
    V = index.vocab_size
    posting_cap = config.posting_cap

    # Stage 1: CSC column slicing for fast vote counting
    csc = index._csc
    ngram_to_col = index._ngram_to_col
    csc_indptr = csc.indptr
    csc_indices = csc.indices
    csc_data = csc.data

    q_cols: list[int] = []
    seen_cols: set[int] = set()

    for n in range(index.n_min, index.n_max + 1):
        for j in range(N - n + 1):
            gram = text_lower[j:j + n]
            col = ngram_to_col.get(gram)
            if col is not None and col not in seen_cols:
                seen_cols.add(col)
                q_cols.append(col)

    if not q_cols:
        return [[] for _ in range(N)]

    votes = np.zeros(V, dtype=np.float32)
    for col in q_cols:
        s = csc_indptr[col]
        e = csc_indptr[col + 1]
        votes[csc_indices[s:e]] += csc_data[s:e]

    nz_mask = votes > 0
    nz_iids = np.where(nz_mask)[0]

    if len(nz_iids) == 0:
        return [[] for _ in range(N)]

    nz_votes = votes[nz_iids].astype(np.float64)
    nz_ngcnt = ngcnt_np[nz_iids].astype(np.float64)

    with np.errstate(divide='ignore', invalid='ignore'):
        nz_recalls = np.where(nz_ngcnt > 0, nz_votes / nz_ngcnt, 0.0)

    nz_log2 = np.log2(nz_ngcnt + 1)
    nz_scores = nz_recalls * nz_log2

    nz_short = nz_ngcnt < 5
    if nz_short.any():
        nz_scores[nz_short] *= np.minimum(1.0, 0.6 + 0.08 * nz_ngcnt[nz_short])

    nz_wlen = wlen_np[nz_iids]
    nz_thr = np.where(
        nz_wlen <= config.short_len,
        config.theta_short,
        config.theta_min,
    )
    above = nz_scores >= nz_thr
    candidate_iids_local = nz_iids[above]

    if len(candidate_iids_local) == 0:
        return [[] for _ in range(N)]

    candidate_mask = np.zeros(V, dtype=np.bool_)
    candidate_mask[candidate_iids_local] = True

    # Stage 2: Text-side posting-list iteration
    all_starts_chunks: list[np.ndarray] = []
    all_iids_chunks: list[np.ndarray] = []

    for n in range(index.n_min, index.n_max + 1):
        for j in range(N - n + 1):
            gram = text_lower[j:j + n]
            posting = frozen.get(gram)
            if posting is None:
                continue
            if posting_cap > 0 and len(posting) > posting_cap:
                continue

            iids = posting[:, 0]
            offsets = posting[:, 1]

            cand_filter = candidate_mask[iids]
            if not cand_filter.any():
                continue

            f_iids = iids[cand_filter]
            f_offsets = offsets[cand_filter]
            starts = j - f_offsets
            word_lens = wlen_np[f_iids]
            ends = starts + word_lens

            valid = (starts >= 0) & (ends <= N)
            if valid.any():
                all_starts_chunks.append(starts[valid])
                all_iids_chunks.append(f_iids[valid])

    if not all_starts_chunks:
        return [[] for _ in range(N)]

    # Phase B: Aggregate votes
    all_starts = np.concatenate(all_starts_chunks)
    all_iids = np.concatenate(all_iids_chunks)

    keys = all_starts.astype(np.int64) * V + all_iids.astype(np.int64)
    unique_keys, vote_counts = np.unique(keys, return_counts=True)

    u_starts = (unique_keys // V).astype(np.int32)
    u_iids = (unique_keys % V).astype(np.int32)
    pos_votes = vote_counts.astype(np.float64)

    # Phase C: Vectorized scoring and filtering
    ng_counts = ngcnt_np[u_iids].astype(np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        recalls = np.where(ng_counts > 0, pos_votes / ng_counts, 0.0)

    log2_ng = np.log2(ng_counts + 1)
    scores = recalls * log2_ng

    short_mask = ng_counts < 5
    if short_mask.any():
        short_cap = np.minimum(1.0, 0.6 + 0.08 * ng_counts[short_mask])
        scores[short_mask] *= short_cap

    w_lens = wlen_np[u_iids]
    thresholds = np.where(
        w_lens <= config.short_len,
        config.theta_short,
        config.theta_min,
    )
    above = scores >= thresholds

    s_starts = u_starts[above]
    s_iids = u_iids[above]
    s_scores = scores[above]
    s_recalls = recalls[above]
    s_wlens = w_lens[above]

    # Build candidate lists, grouped by start position
    candidates: list[list[_Candidate]] = [[] for _ in range(N)]
    words_list = index._words
    wids_list = index._wids

    if len(s_starts) == 0:
        return candidates

    order = np.lexsort((-s_scores, s_starts))
    s_starts = s_starts[order]
    s_iids = s_iids[order]
    s_scores = s_scores[order]
    s_recalls = s_recalls[order]
    s_wlens = s_wlens[order]

    prev_start = -1
    cur_list: list[_Candidate] = []

    for k in range(len(s_starts)):
        i = int(s_starts[k])
        if i != prev_start:
            if prev_start >= 0:
                candidates[prev_start] = cur_list
            cur_list = []
            prev_start = i
        iid = int(s_iids[k])
        wid_val = wids_list[iid]
        cur_list.append(_Candidate(
            word=words_list[iid],
            score=float(s_scores[k]),
            recall=float(s_recalls[k]),
            start=i,
            end=i + int(s_wlens[k]),
            word_id=wid_val if wid_val >= 0 else None,
        ))

    if prev_start >= 0:
        candidates[prev_start] = cur_list

    return candidates


# ---- Phase 2: Forward Saccade ----


def _forward_saccade(
    candidates: list[list[_Candidate]],
    text_len: int,
    config: SNSConfig,
) -> list[SegmentSlot]:
    """Phase 2: greedy segmentation with parafoveal preview.

    Picks segment BOUNDARIES by grouping candidates by end position,
    but keeps ALL candidates per slot (vector of vectors).

    # O(N * C) per pass, where C = avg candidates per position
    """
    slots: list[SegmentSlot] = []
    pos = 0

    while pos < text_len:
        if not candidates[pos]:
            pos += 1
            continue

        by_end: dict[int, list[_Candidate]] = defaultdict(list)
        for c in candidates[pos]:
            by_end[c.end].append(c)

        best_end: Optional[int] = None
        best_total = -math.inf

        for end, cands in by_end.items():
            top = max(c.score for c in cands)
            continuation = 0.0
            if end < text_len and candidates[end]:
                cont_scores = [c.score for c in candidates[end]]
                continuation = max(cont_scores)
                n_cont = len(cont_scores)
                if n_cont > 1:
                    continuation /= math.log2(n_cont + 1)
            total = top + config.lam * continuation

            if total > best_total:
                best_total = total
                best_end = end

        span_len = best_end - pos
        all_cands = [
            (c.word, _coverage_score(c.recall, c.word_len, span_len))
            for c in candidates[pos]
        ]
        all_cands.sort(key=lambda x: x[1], reverse=True)

        slots.append(SegmentSlot(start=pos, end=best_end, candidates=all_cands))
        pos = best_end

    return slots


# ---- Phase 3: Backward Saccade ----


def _backward_saccade(
    slots: list[SegmentSlot],
    candidates: list[list[_Candidate]],
    config: SNSConfig,
) -> list[SegmentSlot]:
    """Phase 3: backward saccade -- boundary correction right-to-left.

    For each pair of adjacent slots, try shifting the boundary by +/-delta.
    If the alternative segmentation improves by epsilon -- replace.

    # O(K * delta_max * C) per iteration
    """
    if len(slots) < 2:
        return slots

    slots = list(slots)

    for _iteration in range(config.max_regression_iterations):
        changed = False

        for k in range(len(slots) - 1, 0, -1):
            left = slots[k - 1]
            right = slots[k]
            boundary = right.start

            left_orig = [c for c in candidates[left.start] if c.end == boundary]
            right_orig = [c for c in candidates[boundary] if c.end == right.end]
            orig_score = (
                (max(c.score for c in left_orig) if left_orig else 0.0) +
                (max(c.score for c in right_orig) if right_orig else 0.0)
            )

            best_alt_score = orig_score
            best_b = boundary

            for delta in range(-config.max_delta, config.max_delta + 1):
                if delta == 0:
                    continue

                new_boundary = boundary + delta
                if new_boundary <= left.start or new_boundary >= right.end:
                    continue
                if new_boundary >= len(candidates):
                    continue

                left_cands = [
                    c for c in candidates[left.start]
                    if c.end == new_boundary
                ]
                right_cands = [
                    c for c in candidates[new_boundary]
                    if c.end == right.end
                ]

                if left_cands and right_cands:
                    alt_score = (max(c.score for c in left_cands) +
                                 max(c.score for c in right_cands))

                    if alt_score > best_alt_score + config.epsilon:
                        best_alt_score = alt_score
                        best_b = new_boundary

            if best_b != boundary:
                left_span = best_b - left.start
                lall = [
                    (c.word, _coverage_score(c.recall, c.word_len, left_span))
                    for c in candidates[left.start]
                ]
                lall.sort(key=lambda x: x[1], reverse=True)
                slots[k - 1] = SegmentSlot(left.start, best_b, lall)

                right_span = right.end - best_b
                rall = [
                    (c.word, _coverage_score(c.recall, c.word_len, right_span))
                    for c in candidates[best_b]
                ]
                rall.sort(key=lambda x: x[1], reverse=True)
                slots[k] = SegmentSlot(best_b, right.end, rall)

                changed = True

        if not changed:
            break

    return slots


# ---- Phase 4: Gap Filling ----


def _edit_distance(a: str, b: str) -> int:
    """Levenshtein distance (standard DP)."""
    if len(a) < len(b):
        return _edit_distance(b, a)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j] + 1, prev[j + 1] + 1, prev[j] + cost))
        prev = curr
    return prev[-1]


def _fuzzy_candidates(
    gap_text: str,
    index: _InvertedIndex,
    config: SNSConfig,
) -> list[tuple[str, float]]:
    """Find ALL fuzzy matches for a gap within edit distance threshold.

    Returns list of (word, score) sorted by score desc. Empty list if none found.
    """
    if len(gap_text) < config.min_gap_for_fuzzy:
        return []

    results: list[tuple[str, float]] = []
    for word, wlen in index.word_len.items():
        if abs(wlen - len(gap_text)) > config.max_edit_distance:
            continue
        dist = _edit_distance(gap_text, word)
        if dist <= config.max_edit_distance:
            score = 1.0 - dist / (max(len(word), len(gap_text)) + 1)
            results.append((word, score))

    results.sort(key=lambda x: x[1], reverse=True)
    return results


def _fill_gaps(
    slots: list[SegmentSlot],
    text: str,
    index: _InvertedIndex,
    config: SNSConfig,
) -> list[SegmentSlot]:
    """Phase 4: fill uncovered zones (fuzzy match / UNK).

    For each gap, returns a SegmentSlot with ALL fuzzy candidates.
    If no candidates found, marks the slot as UNK.
    """
    if not slots:
        gap_text = _normalize(text)
        cands = _fuzzy_candidates(gap_text, index, config)
        if cands:
            return [SegmentSlot(0, len(text), cands)]
        return [SegmentSlot(0, len(text), [(gap_text, 0.0)], is_unk=True)]

    result: list[SegmentSlot] = []
    prev_end = 0

    for slot in sorted(slots, key=lambda s: s.start):
        if slot.start > prev_end:
            gap_text = _normalize(text[prev_end:slot.start])
            cands = _fuzzy_candidates(gap_text, index, config)
            if cands:
                result.append(SegmentSlot(prev_end, slot.start, cands))
            else:
                result.append(SegmentSlot(
                    prev_end, slot.start, [(gap_text, 0.0)], is_unk=True,
                ))
        result.append(slot)
        prev_end = slot.end

    if prev_end < len(text):
        gap_text = _normalize(text[prev_end:])
        cands = _fuzzy_candidates(gap_text, index, config)
        if cands:
            result.append(SegmentSlot(prev_end, len(text), cands))
        else:
            result.append(SegmentSlot(
                prev_end, len(text), [(gap_text, 0.0)], is_unk=True,
            ))

    return result


# ---- Main Class ----


class SaccadicSegmenter:
    """Saccadic N-gram Segmenter -- full pipeline.

    Two ways to create:

    1. From a word list (standalone):
        segmenter = SaccadicSegmenter.from_vocabulary(["buy", "sell", ...])

    2. From a word list + morphological analyzer (Russian, etc.):
        segmenter = SaccadicSegmenter.from_vocabulary_morpho(lemmas, morph)

    Usage:
        slots = segmenter.segment("buyorsell")              # list[SegmentSlot]
        candidates = segmenter.segment_candidates("...")     # list[(span, [words])]
        scored = segmenter.segment_scored("...")              # list[(span, [(word, score)])]
        words = segmenter.segment_to_words("...")             # list[str] (best per slot)
    """

    def __init__(
        self,
        index: _InvertedIndex,
        config: Optional[SNSConfig] = None,
    ) -> None:
        self._index = index
        self._config = config or SNSConfig()

    @classmethod
    def from_vocabulary(
        cls,
        vocabulary: Sequence[str],
        config: Optional[SNSConfig] = None,
    ) -> SaccadicSegmenter:
        """Create from a list of words (standalone, no external dependencies)."""
        cfg = config or SNSConfig()
        index = _InvertedIndex(n_min=cfg.n_min, n_max=cfg.n_max)
        index.build_from_vocabulary(vocabulary)
        return cls(index=index, config=cfg)

    @classmethod
    def from_vocabulary_morpho(
        cls,
        vocabulary: Sequence[str],
        morph_analyzer,
        config: Optional[SNSConfig] = None,
    ) -> SaccadicSegmenter:
        """Create from a list of lemmas + morphological analyzer.

        All inflected forms are indexed. slot.lemma(word) and slot.gram(word) available.
        """
        cfg = config or SNSConfig()
        index = _InvertedIndex(n_min=cfg.n_min, n_max=cfg.n_max)
        index.build_from_vocabulary_morpho(vocabulary, morph_analyzer)
        return cls(index=index, config=cfg)

    # ---- Core API ----

    def segment(self, text: str, verbose: bool = False) -> list[SegmentSlot]:
        """Full pipeline: string -> list of SegmentSlot (vector of vectors).

        Args:
            text: input string (no spaces, possibly with typos)
            verbose: print intermediate results for each phase

        Returns:
            Ordered list of SegmentSlot covering the entire string.
            Each slot holds all candidates sorted by score.
            Empty string -> empty list.
        """
        N = len(text)
        if N == 0:
            return []

        # Phase 1: Activate candidates (CSC path when available)
        if self._index._csc is not None:
            candidates = _activate_candidates_csr(text, self._index, self._config)
        else:
            candidates = _activate_candidates(text, self._index, self._config)

        if verbose:
            print(f"\n{'=' * 60}")
            print(f"Input: '{text}' (len={N})")
            print(f"{'=' * 60}")
            print("\n--- Phase 1: Candidate Activation ---")
            for i in range(N):
                if candidates[i]:
                    top = candidates[i][:5]
                    print(f"  pos {i:2d} '{text[i]}': "
                          f"{[(c.word, f'{c.score:.2f}') for c in top]}")

        # Phase 2: Forward saccade
        slots = _forward_saccade(candidates, N, self._config)

        if verbose:
            print(f"\n--- Phase 2: Forward Saccade ---")
            for slot in slots:
                raw = text[slot.start:slot.end]
                print(f"  {slot}  ->  '{raw}'")

        # Phase 3: Backward saccade
        slots = _backward_saccade(slots, candidates, self._config)

        if verbose:
            print(f"\n--- Phase 3: Backward Saccade ---")
            for slot in slots:
                raw = text[slot.start:slot.end]
                print(f"  {slot}  ->  '{raw}'")

        # Phase 4: Fill gaps
        slots = _fill_gaps(slots, text, self._index, self._config)

        if verbose:
            print(f"\n--- Phase 4: Final Result ---")
            for slot in slots:
                raw = text[slot.start:slot.end]
                if slot.is_unk:
                    print(f"  [{slot.start}:{slot.end}] '{raw}' -> UNK")
                else:
                    ws = [f"{w}({sc:.2f})" for w, sc in slot.candidates]
                    print(f"  [{slot.start}:{slot.end}] '{raw}' -> [{', '.join(ws)}]")

        # Enrich with morphological data (if morpho index was built)
        if self._index.word_lemma:
            for slot in slots:
                if slot.is_unk:
                    continue
                lemmas: dict[str, str] = {}
                grams: dict[str, str] = {}
                for w, _ in slot.candidates:
                    if w in self._index.word_lemma:
                        lemmas[w] = self._index.word_lemma[w]
                    if w in self._index.word_gram:
                        grams[w] = self._index.word_gram[w]
                slot._lemmas = lemmas or None
                slot._grams = grams or None

        return slots

    def segment_candidates(self, text: str) -> list[tuple[str, list[str]]]:
        """Vector of vectors: (span, [words]).

        Each slot is a tuple of (raw_input_span, candidate_words).
        UNK slots have the raw text as single-element list.
        """
        slots = self.segment(text)
        return [
            (text[slot.start:slot.end],
             slot.words if not slot.is_unk else [text[slot.start:slot.end]])
            for slot in slots
        ]

    def segment_scored(self, text: str) -> list[tuple[str, list[tuple[str, float]]]]:
        """Vector of vectors with scores: (span, [(word, score), ...]).

        UNK slots: (span, [(raw_text, 0.0)]).
        """
        slots = self.segment(text)
        return [
            (text[slot.start:slot.end],
             list(slot.candidates) if not slot.is_unk
             else [(text[slot.start:slot.end], 0.0)])
            for slot in slots
        ]

    def segment_softmax(self, text: str, temperature: float = 1.0
                        ) -> list[tuple[str, list[tuple[str, float, bool]]]]:
        """Vector of vectors with softmax probabilities: (span, [(word, prob, is_unk), ...]).

        Uses information-weighted score (bits) for softmax, not recall.
        Temperature controls sharpness: <1 = sharper, >1 = flatter.
        UNK slots: (span, [(raw_text, 1.0, True)]).
        """
        N = len(text)
        if N == 0:
            return []

        if self._index._csc is not None:
            candidates = _activate_candidates_csr(text, self._index, self._config)
        else:
            candidates = _activate_candidates(text, self._index, self._config)

        slots = _forward_saccade(candidates, N, self._config)
        slots = _backward_saccade(slots, candidates, self._config)
        slots = _fill_gaps(slots, text, self._index, self._config)

        result: list[tuple[str, list[tuple[str, float, bool]]]] = []
        for slot in slots:
            span = text[slot.start:slot.end]
            if slot.is_unk or not slot.candidates:
                result.append((span, [(span, 1.0, True)]))
                continue
            bits_by_word = {}
            if slot.start < N:
                for c in candidates[slot.start]:
                    bits_by_word[c.word] = c.score
            scored = [(w, bits_by_word.get(w, r)) for w, r in slot.candidates]
            scores = [s / temperature for _, s in scored]
            max_s = max(scores)
            exps = [math.exp(s - max_s) for s in scores]
            total = sum(exps)
            probs = [(w, e / total, False) for (w, _), e in zip(scored, exps)]
            probs.sort(key=lambda x: x[1], reverse=True)
            result.append((span, probs))
        return result

    # Word boundary pattern: split on spaces, punctuation, dashes
    _TOKEN_RE = re.compile(r'[а-яёА-ЯЁa-zA-Z\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff]+')

    def _match_token_csr(
        self, token: str, max_candidates: int = 10,
    ) -> list[tuple[str, float]]:
        """Fast single-token matching via CSC column slicing (no positional voting).

        For a single token (already split from text by whitespace), skip
        Phase 1 Stage 2 and Phases 2-4 entirely.

        Returns:
            [(word, coverage_score), ...] sorted by score desc. Empty if no matches.
        """
        index = self._index
        config = self._config

        if index._csc is None:
            slots = self.segment(token)
            if not slots:
                return []
            all_cands: list[tuple[str, float]] = []
            for slot in slots:
                if not slot.is_unk:
                    all_cands.extend(slot.candidates)
            return sorted(all_cands, key=lambda x: x[1], reverse=True)[:max_candidates]

        normalized = _normalize(token)
        N = len(normalized)
        if N == 0:
            return []

        csc = index._csc
        ngram_to_col = index._ngram_to_col
        wlen_np = index._wlen_np
        ngcnt_np = index._ngcnt_np
        V = index.vocab_size

        q_cols: list[int] = []
        seen: set[int] = set()
        for n in range(index.n_min, index.n_max + 1):
            for j in range(N - n + 1):
                gram = normalized[j:j + n]
                col = ngram_to_col.get(gram)
                if col is not None and col not in seen:
                    seen.add(col)
                    q_cols.append(col)

        if not q_cols:
            return []

        votes = np.zeros(V, dtype=np.float32)
        csc_indptr = csc.indptr
        csc_indices = csc.indices
        csc_data = csc.data
        for col in q_cols:
            s = csc_indptr[col]
            e = csc_indptr[col + 1]
            votes[csc_indices[s:e]] += csc_data[s:e]

        nz_iids = np.flatnonzero(votes)
        if len(nz_iids) == 0:
            return []

        nz_votes = votes[nz_iids]
        nz_ngcnt = ngcnt_np[nz_iids].astype(np.float64)
        nz_wlen = wlen_np[nz_iids].astype(np.float64)

        recalls = nz_votes / nz_ngcnt
        coverages = np.minimum(nz_wlen, float(N)) / float(N)
        coverage_scores = recalls * coverages

        info_scores = recalls * np.log2(nz_ngcnt + 1)

        short_mask = nz_ngcnt < 5
        if short_mask.any():
            info_scores[short_mask] *= np.minimum(
                1.0, 0.6 + 0.08 * nz_ngcnt[short_mask]
            )

        thresholds = np.where(
            nz_wlen <= config.short_len,
            config.theta_short,
            config.theta_min,
        )
        above = info_scores >= thresholds

        surv_idx = np.where(above)[0]
        if len(surv_idx) == 0:
            return []

        surv_scores = coverage_scores[surv_idx]
        top_order = np.argsort(-surv_scores)[:max_candidates]
        top_nz_idx = surv_idx[top_order]
        top_iids = nz_iids[top_nz_idx]
        top_scores = surv_scores[top_order]

        words_list = index._words
        result: list[tuple[str, float]] = []
        for k in range(len(top_iids)):
            iid = int(top_iids[k])
            result.append((words_list[iid], float(top_scores[k])))

        return result

    def segment_text(self, text: str) -> list[tuple[str, list[tuple[str, float]]]]:
        """Segment natural text: split by whitespace/punctuation first, then SNS per token.

        For tokens found exactly in the vocabulary -> single candidate with score=1.0.
        For unknown tokens -> fast CSC matmul matching.

        Returns same format as segment_scored: [(span, [(word, score), ...]), ...]
        """
        result: list[tuple[str, list[tuple[str, float]]]] = []
        for match in self._TOKEN_RE.finditer(text):
            token = match.group()
            normalized = _normalize(token)

            if normalized in self._index.word_len:
                result.append((token, [(normalized, 1.0)]))
                continue

            candidates = self._match_token_csr(token)
            if candidates:
                result.append((token, candidates))
            else:
                result.append((token, [(normalized, 0.0)]))
        return result

    def segment_to_words(self, text: str) -> list[str]:
        """Convenience: best word per slot.

        UNK segments are wrapped in <...>.
        """
        slots = self.segment(text)
        return [
            slot.best if not slot.is_unk
            else f"<{text[slot.start:slot.end]}>"
            for slot in slots
        ]

    # ---- Accessors ----

    @property
    def vocab_size(self) -> int:
        return self._index.vocab_size

    @property
    def config(self) -> SNSConfig:
        return self._config
