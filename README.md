# SNS -- Saccadic N-gram Segmenter

Bio-inspired word segmentation for continuous text (no spaces). SNS mimics the way humans read: parallel lexical activation via character n-gram matching, forward saccadic jumps, and backward regressions for boundary correction. It is typo-tolerant, language-agnostic, and returns **all** plausible candidates per segment (never commits to a single winner).

## Installation

```bash
pip install sns-segmenter
```

For Russian morphological expansion (pymorphy3):

```bash
pip install sns-segmenter[ru]
```

## Quick Start

### Basic segmentation

```python
from sns import SaccadicSegmenter

vocab = ["machine", "learning", "algorithm", "neural", "network"]
seg = SaccadicSegmenter.from_vocabulary(vocab)

words = seg.segment_to_words("machinelearningalgorithm")
# ["machine", "learning", "algorithm"]
```

### Scored candidates (vector of vectors)

```python
result = seg.segment_scored("machinelearningalgorithm")
for span, candidates in result:
    print(f"{span}: {candidates}")
# machine: [('machine', 1.0)]
# learning: [('learning', 1.0)]
# algorithm: [('algorithm', 1.0)]
```

### Softmax probabilities

```python
result = seg.segment_softmax("machinelearningalgorithm", temperature=1.0)
for span, probs in result:
    for word, p, is_unk in probs:
        print(f"  {word}: {p:.3f}")
```

### Russian with morphology

```python
from sns import SaccadicSegmenter

# pip install sns-segmenter[ru]
import pymorphy3
morph = pymorphy3.MorphAnalyzer()

lemmas = ["купить", "прибор", "хороший"]
seg = SaccadicSegmenter.from_vocabulary_morpho(lemmas, morph)

slots = seg.segment("купилхорошийприбор")
for slot in slots:
    print(f"{slot.best} (lemma={slot.lemma(slot.best)})")
```

## Key Features

- **No single-winner commitment.** Each output slot is a vector of candidates ranked by score. Disambiguation is left to downstream (context, spreading activation, language model).
- **Typo tolerance.** N-gram recall scoring degrades gracefully: a single character substitution destroys at most `n_max` n-grams, preserving most of the evidence.
- **Morphological expansion.** With `pymorphy3`, a vocabulary of 96K lemmas expands to 1.5M inflected forms -- achieving 96.9% exact match on War and Peace.
- **Fast.** CSC sparse matrix + vectorized numpy scoring. Handles 50K+ chars/s on million-word vocabularies.
- **Language-agnostic.** Works with any language that uses character n-grams (tested on Russian, English).

## Performance

Benchmarked on War and Peace (1.85M characters, 1.5M word forms from pymorphy3):

| Metric | Value |
|--------|-------|
| Exact match | 96.9% |
| UNK rate | 1.1% |
| Throughput (segment_text) | 53K chars/s |
| Throughput (segment, continuous) | 8ms per segment |

## Algorithm Overview

SNS runs five phases sequentially:

1. **Phase 0 (offline):** Build an inverted n-gram index from the vocabulary. Each word is decomposed into character n-grams (default: 3-5 chars) with position offsets.
2. **Phase 1:** For each position in the input string, extract n-grams, look them up in the index, and accumulate position-aware votes. Compute information-weighted recall for each candidate.
3. **Phase 2 (Forward saccade):** Greedy left-to-right segmentation with parafoveal preview -- choosing boundaries that maximize current score + lookahead continuation.
4. **Phase 3 (Backward saccade):** Right-to-left regression pass that tries shifting boundaries by +/-delta characters, accepting changes that improve the total score by more than epsilon (hysteresis).
5. **Phase 4 (Gap filling):** Uncovered zones are matched via Levenshtein distance. Unmatched zones become UNK segments.

For the full specification, see [docs/algorithm.md](docs/algorithm.md).

## Configuration

```python
from sns import SNSConfig, SaccadicSegmenter

config = SNSConfig(
    n_min=3,           # min n-gram length
    n_max=5,           # max n-gram length
    theta_min=0.35,    # activation threshold (regular words)
    theta_short=0.6,   # activation threshold (short words)
    lam=0.4,           # parafoveal preview weight
    epsilon=0.1,       # backward saccade hysteresis
    max_delta=2,       # max boundary shift
)
seg = SaccadicSegmenter.from_vocabulary(vocab, config=config)
```

## API Reference

| Method | Returns | Description |
|--------|---------|-------------|
| `segment(text)` | `list[SegmentSlot]` | Full pipeline: all candidates per slot |
| `segment_to_words(text)` | `list[str]` | Best word per slot (UNK wrapped in `<...>`) |
| `segment_candidates(text)` | `list[(span, [words])]` | Span + candidate word list |
| `segment_scored(text)` | `list[(span, [(word, score)])]` | Span + scored candidates |
| `segment_softmax(text, T)` | `list[(span, [(word, prob, is_unk)])]` | Softmax probabilities |
| `segment_text(text)` | `list[(span, [(word, score)])]` | Natural text (splits on whitespace first) |

## Contributing

```bash
git clone https://github.com/kristobalus/sns-segmenter.git
cd sns-segmenter
pip install -e ".[dev]"
pytest tests/ -q
```

## License

MIT
