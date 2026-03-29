"""Inverted n-gram index for SNS."""

from __future__ import annotations

from collections import defaultdict
from typing import Optional, Sequence

import numpy as np
import scipy.sparse as sp

from ._normalize import _normalize


class _InvertedIndex:
    """Compact inverted index: ngram -> numpy array of (internal_id, offset).

    Uses int32 IDs instead of word strings in posting lists -> ~15x memory reduction.
    After build, posting lists are frozen as numpy arrays for fast iteration.

    Internal layout:
      _words[internal_id] = word_string (lookup table)
      _wlen[internal_id]  = word length
      _ngcnt[internal_id] = n-gram count
      _wids[internal_id]  = external word_id (-1 if none)
      _index_frozen[gram] = np.ndarray shape=(N,2) dtype=int32 [(internal_id, offset), ...]
      _csc                = CSC sparse matrix (vocab x ngrams) for Stage 1 column slicing
    """

    def __init__(self, n_min: int = 3, n_max: int = 5) -> None:
        self.n_min = n_min
        self.n_max = n_max
        # Compact word storage by internal ID
        self._words: list[str] = []           # internal_id -> word string
        self._word_to_id: dict[str, int] = {} # word string -> internal_id
        self._wlen: list[int] = []            # internal_id -> len(word)
        self._ngcnt: list[int] = []           # internal_id -> n-gram count
        self._wids: list[int] = []            # internal_id -> external word_id (-1 if none)
        # Posting lists (mutable during build, frozen after)
        self._build_index: dict[str, list[tuple[int, int]]] = defaultdict(list)
        # Frozen posting lists (set by freeze())
        self._index_frozen: dict[str, np.ndarray] = {}
        self._frozen = False
        # Morphological data (compact int-based storage)
        self._lemma_iid: list[int] | np.ndarray = []   # internal_id -> lemma's internal_id (-1 = none)
        self._gram_id: list[int] | np.ndarray = []     # internal_id -> gram_string_id (-1 = none)
        self._gram_strings: list[str] = []              # unique tag strings (~2000 entries)
        self._gram_string_to_id: dict[str, int] = {}
        # CSC sparse matrix (built at freeze time, used for fast column slicing)
        self._csc: Optional[sp.csc_matrix] = None       # shape (vocab_size, num_ngrams)
        self._ngram_to_col: dict[str, int] = {}         # ngram string -> column index
        # Compat: word_string lookups (thin wrappers over compact storage)
        self.ngram_count: _IntProxy = _IntProxy(self)   # word_str -> ngram count
        self.word_len: _WordLenProxy = _WordLenProxy(self)  # word_str -> length
        self.word_ids: _WordIdsProxy = _WordIdsProxy(self)  # word_str -> external id
        # Morphological proxies: backward-compatible str->str access over int arrays
        self.word_lemma: _LemmaProxy = _LemmaProxy(self)  # word_str -> lemma_str
        self.word_gram: _GramProxy = _GramProxy(self)      # word_str -> gram_str

    def _get_or_add_word(self, w: str) -> int:
        """Get internal ID for word, adding it if new."""
        if w in self._word_to_id:
            return self._word_to_id[w]
        iid = len(self._words)
        self._words.append(w)
        self._word_to_id[w] = iid
        self._wlen.append(len(w))
        self._ngcnt.append(0)
        self._wids.append(-1)
        self._lemma_iid.append(-1)
        self._gram_id.append(-1)
        return iid

    def _set_lemma(self, word_iid: int, lemma_iid: int) -> None:
        """Set the lemma for a word (by internal IDs)."""
        self._lemma_iid[word_iid] = lemma_iid

    def _get_or_add_gram(self, gram_str: str) -> int:
        """Get or create an ID for a grammeme tag string."""
        gid = self._gram_string_to_id.get(gram_str)
        if gid is not None:
            return gid
        gid = len(self._gram_strings)
        self._gram_strings.append(gram_str)
        self._gram_string_to_id[gram_str] = gid
        return gid

    def _set_gram(self, word_iid: int, gram_str: str) -> None:
        """Set the grammeme tag for a word (stores as int ID)."""
        self._gram_id[word_iid] = self._get_or_add_gram(gram_str)

    def add_word(self, word: str, word_id: Optional[int] = None) -> None:
        """Add a word to the index."""
        w = _normalize(word)
        if w in self._word_to_id:
            return  # already indexed

        iid = self._get_or_add_word(w)
        if word_id is not None:
            self._wids[iid] = word_id

        if len(w) < self.n_min:
            self._build_index[w].append((iid, 0))
            self._ngcnt[iid] = 1
            return

        count = 0
        for n in range(self.n_min, self.n_max + 1):
            for i in range(len(w) - n + 1):
                gram = w[i:i + n]
                self._build_index[gram].append((iid, i))
                count += 1
        self._ngcnt[iid] = count

    @property
    def index(self) -> dict[str, np.ndarray]:
        """Frozen posting lists. Auto-freezes on first access."""
        if not self._frozen:
            self.freeze()
        return self._index_frozen

    def freeze(self) -> None:
        """Freeze posting lists as numpy arrays + build CSC matrix.

        Builds two data structures:
          1. Legacy posting lists (dict[str, np.ndarray]) for Stage 2 positional voting.
          2. CSC sparse matrix W (vocab x ngrams) for Stage 1 fast column-slicing vote count.
        """
        if self._frozen:
            return
        vocab_size = len(self._words)

        # 1. Legacy posting lists
        self._index_frozen = {}
        for gram, entries in self._build_index.items():
            self._index_frozen[gram] = np.array(entries, dtype=np.int32)

        # 2. Assign column IDs to ngrams
        ngram_to_col: dict[str, int] = {}
        for gram in self._build_index:
            if gram not in ngram_to_col:
                ngram_to_col[gram] = len(ngram_to_col)
        num_ngrams = len(ngram_to_col)
        self._ngram_to_col = ngram_to_col

        # 3. Build CSC matrix (vocab x ngrams) directly
        rows: list[int] = []
        cols: list[int] = []
        for gram, entries in self._build_index.items():
            col = ngram_to_col[gram]
            for iid, _offset in entries:
                rows.append(iid)
                cols.append(col)

        if rows:
            data = np.ones(len(rows), dtype=np.float32)
            coo = sp.coo_matrix(
                (data, (np.array(rows, dtype=np.int32),
                        np.array(cols, dtype=np.int32))),
                shape=(vocab_size, num_ngrams),
                dtype=np.float32,
            )
            self._csc = coo.tocsc()
            self._csc.sum_duplicates()
        else:
            self._csc = sp.csc_matrix((vocab_size, max(num_ngrams, 1)),
                                      dtype=np.float32)

        # 4. Free build-phase storage
        self._build_index.clear()

        # 5. Freeze word metadata as numpy arrays
        self._wlen_np = np.array(self._wlen, dtype=np.int32)
        self._ngcnt_np = np.array(self._ngcnt, dtype=np.int32)
        self._wids_np = np.array(self._wids, dtype=np.int32)

        # 6. Freeze morphological int arrays
        if isinstance(self._lemma_iid, list):
            self._lemma_iid = np.array(self._lemma_iid, dtype=np.int32)
        if isinstance(self._gram_id, list):
            self._gram_id = np.array(self._gram_id, dtype=np.int16)

        self._frozen = True

    def _ensure_frozen(self) -> None:
        if not self._frozen:
            self.freeze()

    def word_by_id(self, iid: int) -> str:
        return self._words[iid]

    @property
    def vocab_size(self) -> int:
        return len(self._words)

    @property
    def num_ngrams(self) -> int:
        if self._frozen:
            return len(self._ngram_to_col) if self._ngram_to_col else len(self._index_frozen)
        return len(self._build_index)

    def build_from_vocabulary(
        self,
        vocabulary: Sequence[str],
        word_ids: Optional[dict[str, int]] = None,
    ) -> None:
        """Build index from a list of words."""
        for w in vocabulary:
            wid = word_ids.get(w) if word_ids else None
            self.add_word(w, word_id=wid)
        self.freeze()

    def build_from_vocabulary_morpho(
        self,
        vocabulary: Sequence[str],
        morph_analyzer,
        word_ids: Optional[dict[str, int]] = None,
    ) -> None:
        """Build index with morphological expansion.

        Each word in vocabulary is treated as a lemma. All inflected forms
        inherit the lemma's word_id and receive grammeme tags.
        """
        for w in vocabulary:
            wid = word_ids.get(w) if word_ids else None
            self.add_word(w, word_id=wid)
            norm = _normalize(w)
            lemma_iid = self._word_to_id[norm]
            self._set_lemma(lemma_iid, lemma_iid)  # lemma points to itself
            for parse in morph_analyzer.parse(w):
                for form in parse.lexeme:
                    fw = _normalize(form.word)
                    self.add_word(form.word, word_id=wid)
                    fw_iid = self._word_to_id[fw]
                    if self._lemma_iid[fw_iid] == -1:
                        self._set_lemma(fw_iid, lemma_iid)
                        self._set_gram(fw_iid, str(form.tag))
        self.freeze()


# ---- Compat proxy classes for word-string keyed access ----


class _IntProxy:
    """Proxy: index.ngram_count[word_str] -> int. Wraps compact arrays."""
    def __init__(self, idx: _InvertedIndex): self._idx = idx
    def __getitem__(self, w: str) -> int:
        iid = self._idx._word_to_id.get(w)
        return self._idx._ngcnt[iid] if iid is not None else 0
    def __contains__(self, w: str) -> bool: return w in self._idx._word_to_id
    def items(self):
        for w, iid in self._idx._word_to_id.items():
            yield w, self._idx._ngcnt[iid]


class _WordLenProxy:
    """Proxy: index.word_len[word_str] -> int."""
    def __init__(self, idx: _InvertedIndex): self._idx = idx
    def __getitem__(self, w: str) -> int:
        iid = self._idx._word_to_id.get(w)
        return self._idx._wlen[iid] if iid is not None else 0
    def __contains__(self, w: str) -> bool: return w in self._idx._word_to_id
    def items(self):
        for w, iid in self._idx._word_to_id.items():
            yield w, self._idx._wlen[iid]


class _WordIdsProxy:
    """Proxy: index.word_ids[word_str] -> external word_id."""
    def __init__(self, idx: _InvertedIndex): self._idx = idx
    def get(self, w: str, default=None):
        iid = self._idx._word_to_id.get(w)
        if iid is None: return default
        v = self._idx._wids[iid]
        return v if v >= 0 else default
    def __getitem__(self, w: str) -> int:
        iid = self._idx._word_to_id[w]
        return self._idx._wids[iid]
    def __contains__(self, w: str) -> bool:
        iid = self._idx._word_to_id.get(w)
        return iid is not None and self._idx._wids[iid] >= 0


class _LemmaProxy:
    """Proxy: index.word_lemma[word_str] -> lemma_str.

    Wraps compact int arrays: _lemma_iid[word_iid] -> lemma_iid -> _words[lemma_iid].
    """
    def __init__(self, idx: _InvertedIndex): self._idx = idx

    def __getitem__(self, w: str) -> str:
        iid = self._idx._word_to_id.get(w)
        if iid is None:
            raise KeyError(w)
        lemma_iid = int(self._idx._lemma_iid[iid])
        if lemma_iid < 0:
            raise KeyError(w)
        return self._idx._words[lemma_iid]

    def get(self, w: str, default: Optional[str] = None) -> Optional[str]:
        iid = self._idx._word_to_id.get(w)
        if iid is None:
            return default
        lemma_iid = int(self._idx._lemma_iid[iid])
        if lemma_iid < 0:
            return default
        return self._idx._words[lemma_iid]

    def __contains__(self, w: str) -> bool:
        iid = self._idx._word_to_id.get(w)
        if iid is None:
            return False
        return int(self._idx._lemma_iid[iid]) >= 0

    def __bool__(self) -> bool:
        """True if any word has a lemma assigned."""
        arr = self._idx._lemma_iid
        if isinstance(arr, np.ndarray):
            return bool(np.any(arr >= 0))
        return any(v >= 0 for v in arr)

    def items(self):
        for w, iid in self._idx._word_to_id.items():
            lemma_iid = int(self._idx._lemma_iid[iid])
            if lemma_iid >= 0:
                yield w, self._idx._words[lemma_iid]


class _GramProxy:
    """Proxy: index.word_gram[word_str] -> grammeme_str.

    Wraps compact int arrays: _gram_id[word_iid] -> gram_string_id -> _gram_strings[id].
    """
    def __init__(self, idx: _InvertedIndex): self._idx = idx

    def __getitem__(self, w: str) -> str:
        iid = self._idx._word_to_id.get(w)
        if iid is None:
            raise KeyError(w)
        gid = int(self._idx._gram_id[iid])
        if gid < 0:
            raise KeyError(w)
        return self._idx._gram_strings[gid]

    def get(self, w: str, default: Optional[str] = None) -> Optional[str]:
        iid = self._idx._word_to_id.get(w)
        if iid is None:
            return default
        gid = int(self._idx._gram_id[iid])
        if gid < 0:
            return default
        return self._idx._gram_strings[gid]

    def __contains__(self, w: str) -> bool:
        iid = self._idx._word_to_id.get(w)
        if iid is None:
            return False
        return int(self._idx._gram_id[iid]) >= 0

    def __bool__(self) -> bool:
        """True if any word has gram data assigned."""
        arr = self._idx._gram_id
        if isinstance(arr, np.ndarray):
            return bool(np.any(arr >= 0))
        return any(v >= 0 for v in arr)

    def items(self):
        for w, iid in self._idx._word_to_id.items():
            gid = int(self._idx._gram_id[iid])
            if gid >= 0:
                yield w, self._idx._gram_strings[gid]
