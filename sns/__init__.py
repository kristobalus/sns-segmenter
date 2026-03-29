"""SNS -- Saccadic N-gram Segmenter.

Bio-inspired word segmentation for continuous text.
"""
from .config import SNSConfig
from .types import SegmentSlot
from .segmenter import SaccadicSegmenter

__version__ = "0.1.0"
__all__ = ["SaccadicSegmenter", "SNSConfig", "SegmentSlot"]
