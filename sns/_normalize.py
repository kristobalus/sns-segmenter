"""Text normalization for SNS."""

from __future__ import annotations


def _normalize(text: str) -> str:
    """Lowercase + yo->ye normalization for Russian."""
    return text.lower().replace("\u0451", "\u0435")
