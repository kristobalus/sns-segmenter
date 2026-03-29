# Saccadic N-gram Segmenter (SNS) — Bio-Inspired Word Segmentation Algorithm for Spaceless Text

**Version:** 2.2
**Authors:** Ildar, Claude (Cognitive Spaces project)
**Date:** March 2026

---

## 1. Problem Statement

Given a continuous string of characters $S$ of length $N$, possibly containing spelling errors (substitutions, deletions, insertions of characters). Given a dictionary $W = \{w_1, w_2, \ldots, w_M\}$ of known words. The task is to split $S$ into a sequence of segments, where each segment is mapped to a **set** of candidate words from $W$, sorted by descending confidence.

The algorithm's output is a **vector of vectors**:

```
[ [(w₁, s₁), (w₂, s₂), ...],  [(w₃, s₃), ...],  ... ]
     segment 0                   segment 1
```

A fundamental design decision: the segmenter **never selects** a single winner. It narrows the candidate space and passes it downstream (in the Cognitive Spaces context — to the knowledge graph for resolution via spreading activation and contextual priming).


## 2. Biological Motivation

The algorithm models three mechanisms observed during human text reading.

### 2.1. Parallel Lexical Activation

When the gaze fixates on a text fragment, all words compatible with the observed characters are activated simultaneously. Words compete with each other; the winner is recognized and simultaneously segmented from the stream. This mechanism is described in detail in the CRM model (Chinese Reading Model, Li & Pollatsek, 2020) for reading Chinese text, which lacks spaces between words.

In SNS, this corresponds to **Phase 1** — candidate activation via an inverted n-gram index with voting.

### 2.2. Saccadic Scanning

The eye does not glide smoothly across text but makes jumps (saccades) of 7–9 characters. Saccade length depends on confidence: familiar text → long jumps, difficulty → short steps. When a mismatch occurs (unfamiliar word, typo), a **regression** happens — a backward saccade to a previously read fragment for reprocessing.

In SNS, this corresponds to **Phase 2** (forward saccade) and **Phase 3** (backward saccade / regression).

### 2.3. Candidate Set Coherence as a Word Boundary Signal

As the observed substring is extended, the set of activated candidates goes through a characteristic dynamic:

1. Short fragment (1–2 characters) — too little information, very many candidates (noise).
2. Medium fragment (3–5 characters) — n-grams become specific, candidates focus into a compact coherent cluster.
3. Fragment equals word length — peak coherence, minimum number of candidates, maximally consistent with each other.
4. Fragment captures the beginning of the next word — coherence **drops sharply**, a second unrelated cluster of candidates appears.

This moment of bifurcation is a word boundary signal. In essence, this is the same *event boundary detection* mechanism that in the hippocampus is responsible for segmenting the stream of experience into episodes: CA1 as a mismatch detector registers a prediction error jump and initiates the beginning of a new episode.


## 3. Algorithm Architecture

SNS consists of five phases, executed sequentially.

```
┌─────────────────────────────────────────────────────────────────┐
│                        Input string S                           │
└───────────────────────────────┬─────────────────────────────────┘
                                │
                    ┌───────────▼───────────┐
                    │   Phase 0 (offline)   │
                    │  Building n-gram      │
                    │   dictionary index    │
                    └───────────┬───────────┘
                                │
                    ┌───────────▼───────────┐
                    │      Phase 1          │
                    │  Candidate activation │
                    │  (n-gram → votes)     │
                    └───────────┬───────────┘
                                │
                       candidates[N]
                     (candidate vector
                      at each position)
                                │
                    ┌───────────▼───────────┐
                    │      Phase 2          │
                    │   Forward saccade     │
                    │ (greedy pass L→R      │
                    │  with parafoveal      │
                    │    preview)           │
                    └───────────┬───────────┘
                                │
                     draft segments
                    (boundaries + candidates)
                                │
                    ┌───────────▼───────────┐
                    │      Phase 3          │
                    │  Backward saccade     │
                    │ (regression R→L,      │
                    │  boundary correction) │
                    └───────────┬───────────┘
                                │
                    corrected segments
                                │
                    ┌───────────▼───────────┐
                    │      Phase 4          │
                    │  Gap filling          │
                    │ (fuzzy match for      │
                    │  uncovered gaps)      │
                    └───────────┬───────────┘
                                │
                    ┌───────────▼───────────┐
                    │        Output         │
                    │  Vector of vectors    │
                    │ [ [(w,s),...], ... ]   │
                    └──────────────────────┘
```


## 4. Detailed Phase Description

### 4.1. Phase 0: Building Memory (offline)

**Input:** dictionary $W = \{w_1, w_2, \ldots, w_M\}$.

**Parameters:**
- $n_{min}$ — minimum character n-gram length (default 3)
- $n_{max}$ — maximum character n-gram length (default 5)

**Algorithm:**

For each word $w$ in the dictionary:

1. Convert to lowercase.
2. If $|w| < n_{min}$: store the entire word as a single "n-gram" with offset = 0.
3. Otherwise: extract all character substrings of lengths from $n_{min}$ to $n_{max}$, recording the position of each n-gram within the word.

**Example.** Word `"прибор"` with $n_{min}=3$, $n_{max}=5$:

```
3-grams: (при, 0), (риб, 1), (ибо, 2), (бор, 3)
4-grams: (приб, 0), (рибо, 1), (ибор, 2)
5-grams: (прибо, 0), (рибор, 1)
```

Total $|G(w)| = 9$ n-grams.

**Data structures:**

- **Inverted index** $I$: for each n-gram $g$, stores a list of pairs $(word, offset)$, where $g$ occurs in $word$ at position $offset$.

```
I["при"] → [("прибор", 0), ("пример", 0), ("природа", 0), ("привет", 0), ...]
I["бор"] → [("прибор", 3)]
I["приб"] → [("прибор", 0)]
```

- $|G(w)|$ — total number of n-grams for each word (for score normalization).
- $L(w)$ — length of each word.

**Complexity:** $O(M \cdot \bar{L})$, where $\bar{L}$ is the average word length.


### 4.2. Phase 1: Candidate Activation

**Input:** string $S$ of length $N$, index $I$.

**Parameters:**
- $\theta_{min}$ — cutoff threshold for regular words (default 0.35)
- $\theta_{short}$ — elevated threshold for short words (default 0.7)
- $L_{short}$ — "short" word boundary (default 3 characters)

**Algorithm:**

1. Initialize an accumulator array $A[0 \ldots N{-}1]$, where each $A[i]$ is a dictionary $\{word \to vote\_count\}$.

2. For each position $j$ in the string and each length $n \in [n_{min}, n_{max}]$:

   a. Extract substring $g = S[j : j{+}n]$.

   b. Look up $g$ in index $I$. For each pair $(word, offset)$ from $I[g]$:

   - Compute the presumed word start position: $start = j - offset$.
   - Check bounds: $start \geq 0$ and $start + L(word) \leq N$.
   - Vote: $A[start][word] \mathrel{+}= 1$.

3. Compute recall and information-weighted score:

$$recall(i, w) = \frac{A[i][w]}{|G(w)|}$$

   This is **word-side recall**: what fraction of the word's n-grams were found in the string at consistent positions. Raw recall is used within Phase 1; the **output score** in SegmentSlot is adjusted by coverage (see below).

   For **internal ranking** (boundary selection in Phases 2-3), an information-weighted score is used:

$$score_{bits}(i, w) = recall(i, w) \cdot \log_2(|G(w)| + 1)$$

   $\log_2(|G(w)| + 1)$ is the maximum number of evidence bits a word can provide. A word with 1 n-gram (3 letters) provides at most 1 bit; a word with 9 n-grams (6 letters) — 3.32 bits. This solves the **short word dominance problem** with large dictionaries: "бор" (1 bit) cannot beat "прибор" (3.32 bits) at equal recall.

   **Additional short word suppression.** Words with fewer than 5 n-grams receive a penalty multiplier:

$$score_{bits}(i, w) \mathrel{\times}= \min\big(1.0, \; 0.6 + 0.08 \cdot |G(w)|\big) \quad \text{if } |G(w)| < 5$$

4. Apply adaptive threshold:

$$\theta(w) = \begin{cases} \theta_{short} & \text{if } L(w) \leq L_{short} \\ \theta_{min} & \text{otherwise} \end{cases}$$

   Candidates with $score_{bits} < \theta(w)$ are discarded.

5. Sort candidates at each position by descending $score_{bits}$.

**Result:** array $candidates[0 \ldots N{-}1]$, where each candidate stores $(word, score_{bits}, recall, start, end)$.

**Triple scoring.** Three related quantities are used internally:

1. **Raw recall** $\in [0,1]$ — fraction of the word's n-grams found in the string. Computed in Phase 1, stored in `_Candidate.recall`.
2. **$score_{bits}$** — information-weighted recall for internal ranking (boundary selection in Phases 2-3).
3. **Coverage-adjusted score** $\in [0,1]$ — the **output score** in SegmentSlot, computed when building the slot:

$$score_{out}(w, \text{span}) = recall(w) \cdot \frac{\min(L(w), L(\text{span}))}{L(\text{span})}$$

   Coverage adjustment solves the short word problem in the output: without correction, "маш" gets recall=1.0 in span "машинное" (8 characters), although it covers only 3 of 8 characters. With correction: $1.0 \times 3/8 = 0.375$. Two independent questions are combined multiplicatively: (a) what fraction of the word's n-grams matched? (b) what fraction of the span does the word cover?

The separation of $score_{bits}$ and $score_{out}$ was discovered during testing with a real ConceptNet dictionary (128K words): without information-weighting, short words fragment the entire input (1/10 correctness -> 8/10 with fix). Coverage adjustment was added for output score correctness.

**Why recall, not Jaccard.** In a substring at the boundary of two concatenated words, "junk" n-grams inevitably appear (capturing characters from both words). Dividing by $|G(word)|$ instead of $|G(word) \cup G(substring)|$ ignores these artifacts and evaluates only how fully the word is "represented" in the given string fragment.

**Error resilience property.** Substituting a character within a word destroys only those n-grams that contained the changed character. With n-gram length $n$ and one typo, at most $n$ n-grams from each size class are lost, which for sufficiently long words keeps the score above the threshold.

**Complexity:** $O(N \cdot (n_{max} - n_{min} + 1) \cdot \bar{k})$, where $\bar{k}$ is the average number of entries in the index per n-gram.


### 4.2.1. Alternative Implementation: CSR Sparse Matrix (v2.2)

The Phase 1 inverted index admits an equivalent but significantly more efficient implementation via sparse matrices. Key observation: n-gram voting for candidate words is a matrix-vector multiplication.

#### Isomorphism with Hopfield Associative Memory

The inverted index $I$ is essentially a **transposed sparse weight matrix**. The voting operation (each n-gram activates all words it appears in) is a **matrix-vector multiplication**. Recall normalization (dividing by $|G(w)|$) is **pattern-normalized Hopfield retrieval**: the closest word in memory is recovered from the observed n-gram pattern, with the score normalized by the stored pattern length rather than the query length (recall, not precision).

Thus, Phase 1 of SNS is a single step of associative retrieval from a sparse Hopfield-like memory with pattern-side normalization.

#### CSR Matrix W

Define a binary matrix $W$ of size $(M \times D)$, where:
- $M$ — dictionary size (number of words),
- $D$ — number of unique n-grams across the entire dictionary.

$$W_{ij} = \begin{cases} 1 & \text{if word } w_i \text{ contains n-gram } g_j \\ 0 & \text{otherwise} \end{cases}$$

The matrix is stored in CSR (Compressed Sparse Row) format, optimal for row-wise matrix-vector multiplication.

#### Two-Stage Retrieval

**Stage 1 — matmul (recall computation):**

1. Extract the set of unique n-grams from the input string $S$ and build a sparse binary query vector $q \in \{0,1\}^D$, where $q_j = 1$ if n-gram $g_j$ is present in the input string.

2. Compute the vote vector:

$$votes = W \cdot q$$

where $votes_i = \sum_j W_{ij} \cdot q_j$ — the number of word $w_i$'s n-grams found in the input string.

3. Normalize by the number of n-grams in each word:

$$recall_i = \frac{votes_i}{|G(w_i)|}$$

4. Select the top-$K$ candidates by recall (typically $K \sim 1000$).

**Stage 2 — positional voting (start position recovery):**

Stage 1 determines *which* words are activated, but not *where* they start in the string. For the top-$K$ candidates, an **offset table** is used: for each word, it stores a list of pairs (ngram_column_index, offset_in_word), packed into a flat numpy array for efficient access.

For each candidate $w_i$ from the top-$K$:
1. For each of its n-grams $g_j$ present in the query: find all positions of $g_j$ in the input string.
2. Compute the presumed word start position: $start = pos\_in\_string - offset\_in\_word$.
3. Vote for $start$: select the position with the maximum number of consistent votes.

#### Advantages of CSR Implementation

| Characteristic | Inverted index (v2.1) | CSR sparse matrix (v2.2) |
|---|---|---|
| Memory (1.5M word forms) | ~860 MB (Python dict + strings) | ~150 MB (CSR int32 + offset table) |
| Phase 1 speed | Python loop over posting lists | scipy sparse matmul (optimized C) |
| Expected speedup | baseline | 10--100x for Stage 1 |
| Stage 2 scope | All $M$ words | Only $K$ candidates ($K \ll M$) |

The ~7x memory reduction is achieved by: (a) replacing Python strings with int32 column indices, (b) replacing Python dict with numpy CSR arrays, (c) eliminating duplication (each n-gram is stored once as a column index rather than copied into each posting list).

The 10--100x speedup for Stage 1 is achieved by: (a) scipy CSR matmul is implemented in C/C++ with cache optimization, (b) vectorized numpy operations instead of Python for-loops.

#### Formulas

Recall via matmul:

$$votes_i = \sum_{j=0}^{D-1} W_{ij} \cdot q_j$$

$$recall_i = \frac{votes_i}{|G(w_i)|}$$

Information-weighted score (same as v2.1):

$$score\_bits_i = recall_i \cdot \log_2(|G(w_i)| + 1)$$

#### Offset Table (Stage 2)

For each word $w_i$, a flat-packed array of pairs is stored:

```
offsets[w_i] = [(ngram_col_0, offset_0), (ngram_col_1, offset_1), ...]
```

Packing: two numpy arrays — `offset_data` (int32, containing pairs) and `offset_ptr` (int32, start/end pointers for each word, analogous to CSR indptr). Total size: $O(\text{nnz}(W))$ int32 values.

#### Equivalence

The CSR implementation produces **mathematically identical** recall values for the voting stage. The only difference is in Stage 2: the inverted index computes positions for all words in parallel with voting, while the CSR version computes positions only for the top-$K$ after matmul. With a sufficiently large $K$, results are identical; with a small $K$, weak candidates that would have passed the threshold at a specific position in the inverted index may be lost.


### 4.3. Phase 2: Forward Saccade

**Input:** $candidates[0 \ldots N{-}1]$, string length $N$.

**Parameter:**
- $\lambda$ — parafoveal preview weight (default 0.4)

**Algorithm:**

```
pos ← 0
slots ← []

while pos < N:
    if candidates[pos] is empty:
        pos ← pos + 1        // skip character with no candidates
        continue

    // Group candidates by end position
    by_end ← group candidates[pos] by candidate.end

    // Select the best end position (= segment boundary)
    // score_bits is used for ranking
    for each end in by_end:
        top ← max(score_bits(by_end[end]))
        cont ← max(score_bits(candidates[end]))
        // Damping: dense position (many candidates) = noisy signal
        if |candidates[end]| > 1:
            cont ← cont / log₂(|candidates[end]| + 1)
        total(end) ← top + λ · cont

    best_end ← argmax_end total(end)

    // Collect ALL candidates at this position (not just those with best_end)
    all_cands ← [(c.word, c.score) for c in candidates[pos]]
    sort all_cands by score desc

    slots.append(SegmentSlot(start=pos, end=best_end, candidates=all_cands))
    pos ← best_end           // saccade: jump to end of segment
```

**Key decisions:**

1. **Boundary is determined by the best end, but all candidates are retained.** The boundary is needed only to know where to start the next segment. Within the slot, all candidates remain — even those whose length does not match the chosen $best\_end$ — because they may turn out to be correct under an alternative segmentation.

2. **Parafoveal preview ($\lambda$) with damping.** When evaluating each $end$ option, not only the current candidate's score is considered, but also the maximum score of candidates at position $end$ (i.e., those that would "go next"). With a large dictionary, there are many candidates at every position, and continuation score ≈ const. To avoid systematic preference for fragmentation, continuation is divided by $\log_2(C + 1)$, where $C$ is the number of candidates at the continuation position. A dense position (64 candidates) gives 6x less continuation bonus than a position with 1 candidate. Analogy: during reading, peripheral vision captures 14–15 characters to the right of the fixation point, but peripheral resolution is lower than foveal.

3. **Adaptive saccade length.** Implicitly achieved through the construction: if the candidate is long and confident, the jump is long; if candidates are short or uncertain, jumps are small.

**Complexity:** $O(N \cdot \bar{C})$, where $\bar{C}$ is the average number of candidates per position.


### 4.4. Phase 3: Backward Saccade (Regression)

**Input:** list of slots from Phase 2, $candidates[0 \ldots N{-}1]$.

**Parameters:**
- $\varepsilon$ — hysteresis (default 0.1)
- $\delta_{max}$ — maximum boundary shift (default 2)

**Algorithm:**

For each pair of adjacent slots $(slot_{k{-}1}, slot_k)$, traversing right to left:

1. Current boundary: $b = slot_k.start$.
2. Current best score: $S_{orig} = best\_score(slot_{k{-}1}) + best\_score(slot_k)$.
3. For each $\delta \in [-\delta_{max}, \delta_{max}] \setminus \{0\}$:

   a. New boundary $b' = b + \delta$.

   b. Check that $b'$ does not exceed the bounds of either slot.

   c. Find candidates for the left part $[slot_{k{-}1}.start, b')$ and the right part $[b', slot_k.end)$.

   d. If both sides have candidates and the combined best score $S_{alt} > S_{orig} + \varepsilon$: record $b'$ as the best alternative.

4. If a better alternative is found: rebuild both slots with the new boundary, including **all** candidates at the corresponding positions.

**Hysteresis $\varepsilon$.** Prevents small meaningless boundary shifts — correction occurs only with substantial improvement. Analogy: regression during reading is triggered only with sufficient mismatch, not with every minor difficulty.

**Complexity:** $O(K \cdot \delta_{max} \cdot \bar{C})$, where $K$ is the number of slots.


### 4.5. Phase 4: Gap Filling

**Input:** list of slots, original string $S$, index $I$.

**Parameter:**
- $d_{max}$ — maximum Levenshtein distance for fuzzy match (default 2)

**Algorithm:**

1. Identify positions not covered by any slot.
2. For each uncovered gap $[a, b)$:

   a. Extract substring $gap = S[a:b]$.

   b. Find all words in the dictionary with Levenshtein distance $\leq d_{max}$ from $gap$ (with constraint $|L(w) - |gap|| \leq d_{max}$).

   c. Compute score:

$$score_{fuzzy}(w) = 1 - \frac{d(gap, w)}{\max(|gap|, |w|) + 1}$$

   d. If candidates are found: create a slot with all candidates (sorted by score). If none found: mark as UNK.

**Purpose.** Phase 4 is a "safety net" for fragments that were not covered by n-gram activation (e.g., due to severe typos that changed the word length). Fuzzy match is a more expensive but more robust operation, applied only to uncovered gaps.


## 5. Output Format

All "flat" methods return a **span** — a fragment of the original string to which the slot corresponds. This allows downstream to determine what text was in the input and detect OOV forms (when the span does not match any candidate exactly).

### 5.1. Vector of Vectors (primary format)

Each slot is a tuple `(span, [candidates])`.

```python
segment_candidates("быстраяпрограма")
→ [
    ("быстрая", ["быстрая", "быстро", "быстрый"]),   # span → candidates
    ("програма", ["программа"]),                       # span with typo → corrected candidate
  ]
```

### 5.2. Vector of Vectors with Scores

Scores are **coverage-adjusted recall** ∈ [0, 1]: `recall * min(word_len, span_len) / span_len`. Answers the question "how well does this word explain the observed span?".

```python
segment_scored("быстраяпрограма")
→ [
    ("быстрая", [("быстрая", 1.00), ("быстро", 0.67), ("быстрый", 0.50)]),
    ("програма", [("программа", 0.90)]),
  ]
# span "програма" ≠ candidate "программа" → OOV form, can be added to vocabulary
```

### 5.3. UNK Segments

Uncovered gaps for which no candidate is found are marked `is_unk=True`. In flat methods, the UNK span equals the single candidate.

```python
segment_candidates("neuralxyznetwork")
→ [
    ("neural", ["neural"]),
    ("xyz", ["xyz"]),        # UNK: no candidate matched
    ("network", ["network"]),
  ]
```

### 5.4. Softmax Normalization

Each slot is a tuple `(span, [(word, probability, is_unk), ...])`. Softmax is computed over $score_{bits}$ (information-weighted), not over recall:

$$P(w_j \mid \text{slot}_i) = \frac{\exp\big(score_{bits}(w_j) / T\big)}{\sum_{k} \exp\big(score_{bits}(w_k) / T\big)}$$

where $T$ is temperature: $T < 1$ → sharp distribution, $T > 1$ → flat distribution.

```python
segment_softmax("купитьприбор", temperature=1.0)
→ [
    ("купить", [("купить", 0.063, False), ("купиться", 0.025, False), ...]),
    ("прибор", [("прибор", 0.156, False), ("прибой", 0.052, False), ...]),
  ]
# Sum of probabilities in each slot = 1.0
```

UNK segments — degenerate distribution (delta function):

```python
segment_softmax("neuralxyznetwork")
→ [
    ("neural", [("neural", 0.15, False), ...]),
    ("xyz",    [("xyz", 1.0, True)]),             # UNK: P=1.0, is_unk=True
    ("network",[("network", 0.12, False), ...]),
  ]
```

Softmax output is convenient for downstream: spreading activation can use $P(w_j)$ directly as initial activation of CS graph nodes, and temperature controls the confidence level of the perceptual frontend.


## 6. Parameter Summary

| Parameter | Notation | Default Value | Role |
|---|---|---|---|
| Minimum n-gram length | $n_{min}$ | 3 | Lower bound for character substrings |
| Maximum n-gram length | $n_{max}$ | 5 | Upper bound for character substrings |
| Cutoff threshold (regular words) | $\theta_{min}$ | 0.35 | Minimum recall for candidate activation |
| Cutoff threshold (short words) | $\theta_{short}$ | 0.60 | Elevated threshold for words ≤ $L_{short}$ (≤0.68 after cap) |
| "Short word" boundary | $L_{short}$ | 3 | Words no longer than this are considered short |
| Preview weight | $\lambda$ | 0.4 | Influence of continuation on boundary selection |
| Correction hysteresis | $\varepsilon$ | 0.1 | Minimum improvement required for boundary shift |
| Max. shift during regression | $\delta_{max}$ | 2 | Search radius for alternative boundary |
| Max. edit distance (fuzzy) | $d_{max}$ | 2 | Tolerance for fuzzy match in Phase 4 |


## 7. Computational Complexity

| Phase | Complexity | Comment |
|---|---|---|
| Phase 0 (offline) | $O(M \cdot \bar{L})$ | One-time at dictionary load |
| Phase 1 (inverted index) | $O(N \cdot \Delta n \cdot \bar{k})$ | $\Delta n = n_{max} - n_{min} + 1$, $\bar{k}$ — index fanout |
| Phase 1 (CSR, Stage 1) | $O(\text{nnz}(W) \cdot \text{nnz}(q))$ | Sparse matmul; in practice $O(M_{active} \cdot \bar{g})$ where $M_{active}$ — words with nonzero recall, $\bar{g}$ — average n-grams per word |
| Phase 1 (CSR, Stage 2) | $O(K \cdot \bar{g} \cdot \bar{p})$ | $K$ — top-K candidates, $\bar{g}$ — average n-grams per word, $\bar{p}$ — average positions of n-gram in string |
| Phase 2 | $O(N \cdot \bar{C})$ | $\bar{C}$ — average number of candidates per position |
| Phase 3 | $O(K \cdot \delta_{max} \cdot \bar{C})$ | $K$ — number of slots (≈ number of words in string) |
| Phase 4 | $O(G \cdot M)$ | $G$ — total length of uncovered gaps; worst case |

For typical inputs (dictionary of 50–100K words, string of 20–100 characters), the algorithm runs in fractions of a millisecond. The CSR implementation is especially beneficial with large dictionaries (1M+ word forms), where the Python loop over posting lists becomes a bottleneck, while sparse matmul scales linearly with the number of nonzero elements.


## 8. Error Resilience

### 8.1. Character Substitution

Substituting one character destroys at most $n_{max}$ n-grams from each size class. For a word of length $L$, the total number of n-grams:

$$|G(w)| = \sum_{n=n_{min}}^{n_{max}} (L - n + 1)$$

Losing a few n-grams reduces the score but does not zero it. With $L = 7$, $n \in [3,5]$: $|G| = 5 + 4 + 3 = 12$, loss of 3 n-grams → score ≥ 0.75.

### 8.2. Character Deletion

Deleting a character **shifts** the positions of all subsequent n-grams by 1 to the left. This breaks offset consistency during voting — n-grams vote for the wrong start position. This is the most problematic error type for the current algorithm version.

Current solution: Phase 4 handles uncovered gaps via edit distance. Potential improvement for v3: position tolerance $\pm\delta$ during voting (fuzzy voting).

### 8.3. Character Insertion

Analogous to deletion in terms of offset shifting, handled by the same mechanism.


## 9. Known Limitations

1. **Character deletions/insertions** break position consistency during voting. The current Phase 4 (fuzzy match) compensates for this, but at the cost of expensive edit distance computation across the entire dictionary.

2. **Short words** (1–2 characters) cannot generate n-grams when $n_{min} = 3$ and are handled via exact matching, which provides no error resilience.

3. **Ambiguous overlaps.** In v2.0, this was a critical problem: with a 128K word dictionary, short words (3 letters) systematically beat long ones due to identical recall=1.0. In v2.1, information-weighted scoring ($score_{bits} = recall \cdot \log_2(|G|+1)$), continuation damping, and short-word penalty were introduced, raising correctness from 1/10 to 8/10. Remaining ambiguities (morphological forms of the same word) are resolved downstream via SA on the graph.

4. **Fuzzy match scaling.** Full dictionary enumeration in Phase 4 has complexity $O(G \cdot M)$. For large dictionaries, pre-filtering is required (e.g., BK-tree or SymSpell).


## 10. Integration with Cognitive Spaces

SNS is designed as a **perceptual frontend** for the Cognitive Spaces architecture. Integration points:

### 10.1. Dictionary = Graph Nodes

The dictionary $W$ is not a flat list — it is a set of nodes in the CS graph. Each word has connections to frames (FrameNet/VerbNet), semantic fields, and other words.

### 10.2. Contextual Priming

After recognizing the first segment, its node in the graph activates related nodes via spreading activation. This activation is added as a bonus to candidate scores in subsequent slots:

$$score'(w) = score_{ngram}(w) + \alpha \cdot activation_{SA}(w)$$

This turns sequential segmentation into a context-dependent process: having recognized "купить" (buy), the system increases the probability of "прибор" (device), "товар" (goods), "билет" (ticket) in the next slot — analogous to lexical priming during reading.

### 10.3. Disambiguation

The final selection from the candidate vector in each slot is made not by the segmenter, but by the CS graph via:

- SA activation from context (previous words, conversation topic)
- Frame constraints (verb "купить" expects an object in a specific frame)
- Frequency preferences (stored as node weights in the graph)

### 10.4. Event Boundary Detection

The candidate set coherence bifurcation signal (the moment when the candidate set diverges as the substring is extended) can be fed as an event boundary signal to the hippocampal circuit of CS (DG → CA3 → CA1), initiating the creation of a new episodic node.


## 11. Relation to Existing Work

| Method | Common with SNS | Difference from SNS |
|---|---|---|
| Bidirectional Maximum Matching (BiMM) | Bidirectional scanning | Greedy exact match, no fuzzy, no multiple candidates |
| Beam search + char LM (Doval 2019) | Character-level pass, multiple hypotheses | Probability from LM, not n-gram set coherence |
| MiNgMatch (2019) | N-gram string coverage | No fuzzy match, single exact coverage |
| CRM (Li & Pollatsek 2020) | Parallel activation + competition | Cognitive reading model, not a segmentation algorithm |
| FastText subword | Character n-grams for word representation | Does not segment, builds embeddings |

Unique combination in SNS: **inverted n-gram index for fuzzy activation** + **coherence as a boundary signal** + **saccadic two-pass scheme** + **vector of vectors as output** (no early commit).


## 12. Future Directions (v3)

1. **Fuzzy voting.** Position tolerance $\pm\delta$ during voting — convolution instead of point matching. Solves the deletion/insertion problem.

2. **Contextual priming from CS.** Candidate score = n-gram recall + SA activation from already recognized words.

3. **Word frequency.** Incorporating word frequency into scoring: $score'(w) = score(w) \cdot \log(freq(w) + 1)$. The most powerful disambiguation signal in psycholinguistics (word frequency effect). Frequencies can be sourced from ConceptNet edge counts as a proxy.

4. **Lateral inhibition (Phase 1.5).** Iterative suppression of overlapping candidates, analogous to the CRM model (Li & Pollatsek, 2020): candidates occupying the same character positions compete through mutual suppression proportional to overlap and activation strength.

5. **Beam search in Phase 2.** Replacing the greedy saccade with beam search (width=3, depth=2-3) to evaluate complete segmentations instead of local decisions. Includes a fragmentation penalty: a penalty for each additional segment.

6. **Merge in Phase 3.** In addition to boundary shifting, backward saccade attempts merging two adjacent slots into one (if a candidate exists that covers both slots).

7. **BK-tree / SymSpell for Phase 4.** Pre-filtering by edit distance instead of full dictionary enumeration.

8. **Index compaction.** Replacing string keys with int IDs, numpy-packed posting lists → memory reduction from ~250 MB to ~40 MB for a 128K dictionary.

9. **IDF-weighted n-grams.** Skipping high-frequency n-grams (IDF < threshold) during voting → 5-10x speedup of Phase 1.

10. **Coherence formalization.** Explicit computation of $coherence(l) = |C(l) \cap C(l{+}1)| / |C(l{+}1)|$ as the substring is extended, for use as an additional boundary signal.


## 13. Changelog

### v2.3 (March 2026)

**Optimization: removing redundant storage, CSC hybrid.**

Three optimization stages led to 38x compression of posting data:

| Stage | What was removed | Savings |
|-------|-----------------|---------|
| 1 | Offset table (`_offset_data`, `_offset_ptrs`) | -505 MB |
| 2 | CSR matrix (replaced with direct CSC assembly) | -257 MB |
| 3 | Lemma/gram dict[str,str] → numpy int arrays | -415 MB |

**Final Phase 1 architecture (CSC hybrid):**

1. **Stage 1:** CSC sparse matmul (`_csc.T @ q` via column slicing) → top-K candidates. CSC format instead of CSR: 87x matmul speedup, since the query accesses columns.
2. **Stage 2:** Legacy posting lists (`_index_frozen`) with boolean mask from Stage 1 — filtering 75% of entries.
3. **segment_text() fast path:** For tokens with spaces — CSC column slicing without Phases 2-4. 105x speedup.

**Posting data:** 1019 MB → **27 MB** (38x).

**Performance (1.5M word forms, "War and Peace"):**
- `segment_text()`: 6.8K → **53K chars/s** (8x)
- `segment()` continuous: 93ms → **8ms** (12x)
- `segment_text()` per token (fast path): 34ms → **0.33ms** (105x)
- Exact match: 96.9% (stable)

### v2.2 (March 2026)

**CSR sparse matrix implementation of Phase 1.**

**Motivation:** When scaling the dictionary to 1.5M word forms (pymorphy3), the Python dict inverted index uses ~860 MB and operates via Python for-loops, which becomes a bottleneck.

**Key observation (Hopfield):** Phase 1 (n-gram voting) is isomorphic to associative retrieval from a sparse Hopfield-like memory. The inverted index is a transposed weight matrix; voting is matmul; recall normalization is pattern-normalized retrieval.

**Architectural significance:** Formulating Phase 1 as sparse matmul opens the path to: (a) GPU acceleration via `cupy.sparse` or `torch.sparse`, (b) batch processing of multiple strings with a single matmul, (c) differentiable scoring (replacing binary weights with learnable ones).

### v2.1 (March 2026)

**Problem:** When testing with a real ConceptNet dictionary (128K Russian words), catastrophic degradation was discovered — correctness 1/10. Short words (3 letters) systematically beat long ones due to recall = 1/1 = 1.0.

**Diagnosis** (based on expert discussion — cognitive psychologist, information theorist, algorithm engineer):

1. **Score is blind to word length.** Recall is the same for "бор" (1/1 = 1.0) and "прибор" (9/9 = 1.0), although the information value differs by an order of magnitude.
2. **Parafoveal preview rewards fragmentation.** With 128K words, continuation ≈ 1.0 at every position → positive feedback loop for splitting.
3. **Backward saccade compared incompatible metrics** (recall vs bits), leading to false boundary "improvements."

**Fixes:**

| # | Change | Effect |
|---|--------|--------|
| 1 | $score_{bits} = recall \cdot \log_2(\|G\|+1)$ | Long words dominate at equal recall |
| 2 | Continuation damping: $cont / \log_2(C+1)$ | Dense positions do not give false bonus |
| 3 | Short-word penalty: $\times \min(1, 0.6 + 0.08\|G\|)$ | Additional penalty for ≤4-letter words |
| 4 | Dual scoring: bits for boundaries, recall for output | Interpretable output ∈ [0,1] |
| 5 | Backward saccade: consistent bits-based comparison | No false corrections |

**Result:** correctness 1/10 → 8/10.

### v2.1.1 (March 2026)

**Refinements based on code review (Feynman) and testing:**

| # | Change | Effect |
|---|--------|--------|
| 1 | ё→е normalization (`_normalize()`) in index and input | Correctness 8/10 → 10/10; "идёт" finds "идет" |
| 2 | `theta_short` 0.7→0.6 | 3-letter words can activate again (cap×log₂=0.68 > 0.6) |
| 3 | pipeline.py: removed incorrect `theta_min=min_similarity` | Cosine similarity (0.3) ≠ bits threshold (0.35) |
| 4 | WordTable: reverse index `_id_to_word` | `find_similar` O(V²) → O(V) |
| 5 | `segment_softmax()` on bits-based score | "прибор"(0.156) >> "приб"(0.030) at identical recall |
| 6 | 3-tuple in softmax: `(word, prob, is_unk)` | UNK explicitly marked in output |
| 7 | Span in all flat methods: `(span, [candidates])` | Downstream sees original segment text for OOV detection |

**Result:** correctness 10/10. 48 SNS tests, 86 total.

### v2.1.2 (March 2026)

**Morphological expansion and coverage scoring.**

| # | Change | Effect |
|---|--------|--------|
| 1 | `from_vocabulary_morpho(vocab, morph)` — lemma expansion via pymorphy3 | 96K lemmas → 1.5M word forms |
| 2 | `slot.lemma(word)` / `slot.gram(word)` — grammar in output | Form → lemma → ConceptNet node |
| 3 | `segment_text()` — split by spaces, SNS only for unknown tokens | Correct handling of text with spaces |
| 4 | Coverage scoring: `score = recall × min(word_len, span_len) / span_len` | "маш"(3ch) in span(8ch): 1.0→0.38 |

**Benchmark: "War and Peace" (1.85M characters, 6516 paragraphs)**

| Metric | ConceptNet (96K lemmas) | + pymorphy3 (1.5M forms) |
|--------|------------------------:|-------------------------:|
| Exact match | 65.2% | **96.9%** |
| Fuzzy match | 20.7% | 2.1% |
| UNK | 14.1% | **1.1%** |
| Throughput | 4,865 chars/s | **6,830 chars/s** |
| Memory (index) | 151 MB | 2,552 MB |

96.9% exact match on the full Tolstoy text. The remaining 1.1% UNK are proper nouns (Буонапарте, Шерер) and archaic forms. The morphological dictionary speeds up processing (fewer misses → less fuzzy search), but increases memory by 17x (index compaction needed, see roadmap §12.8).
