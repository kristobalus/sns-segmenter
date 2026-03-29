"""SNS configuration dataclass."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SNSConfig:
    """Parameters for the Saccadic N-gram Segmenter.

    See docs/algorithm.md for detailed description of each parameter.
    """
    # N-gram index
    n_min: int = 3
    n_max: int = 5

    # Phase 1: Candidate activation
    theta_min: float = 0.35       # threshold for regular words
    theta_short: float = 0.6      # stricter threshold for short words
    short_len: int = 3            # words <= this length are "short"
    posting_cap: int = 0          # max posting list entries per n-gram (0 = no cap)

    # Phase 2: Forward saccade
    lam: float = 0.4              # parafoveal preview weight

    # Phase 3: Backward saccade
    epsilon: float = 0.1          # hysteresis for boundary correction
    max_delta: int = 2            # max boundary shift (chars)
    max_regression_iterations: int = 3  # max backward pass iterations

    # Phase 4: Gap filling
    max_edit_distance: int = 2    # max edit distance for fuzzy match
    min_gap_for_fuzzy: int = 3    # min gap length to attempt fuzzy match
