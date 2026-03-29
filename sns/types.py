"""SNS output data structures."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SegmentSlot:
    """One slot in the output: a span [start, end) with ALL plausible words.

    Primary output of the segmenter. Each slot holds every surviving candidate
    sorted by score descending. The segmenter never commits to a single winner.

    Morphological info (when built with morph_analyzer):
      slot.lemma("говорила") -> "говорить"
      slot.gram("говорила")  -> "VERB,impf,tran femn,sing,past,indc"
    """
    start: int
    end: int
    candidates: list[tuple[str, float]]  # [(word, score), ...] sorted by score desc
    is_unk: bool = False
    _lemmas: Optional[dict[str, str]] = field(default=None, repr=False)
    _grams: Optional[dict[str, str]] = field(default=None, repr=False)

    @property
    def words(self) -> list[str]:
        return [w for w, _ in self.candidates]

    @property
    def best(self) -> str:
        return self.candidates[0][0] if self.candidates else "?"

    @property
    def best_score(self) -> float:
        return self.candidates[0][1] if self.candidates else 0.0

    @property
    def length(self) -> int:
        return self.end - self.start

    def lemma(self, word: str) -> Optional[str]:
        """Get lemma for a candidate word (if morpho index was used)."""
        return self._lemmas.get(word) if self._lemmas else None

    def gram(self, word: str) -> Optional[str]:
        """Get grammemes string for a candidate word."""
        return self._grams.get(word) if self._grams else None

    def __repr__(self) -> str:
        if self.is_unk:
            return f"UNK[{self.start}:{self.end}]"
        cands = ", ".join(f"{w}({s:.2f})" for w, s in self.candidates)
        return f"[{self.start}:{self.end}]({cands})"


@dataclass
class _Candidate:
    """Internal candidate for phases 2-3."""
    word: str
    score: float      # information-weighted score (bits) -- for boundary selection
    recall: float     # raw n-gram recall in [0,1] -- word-side match quality
    start: int
    end: int
    word_id: Optional[int] = None

    @property
    def word_len(self) -> int:
        return self.end - self.start
