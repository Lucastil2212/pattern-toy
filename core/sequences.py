"""Data structures for sequences A and B (design_document §4)."""

from __future__ import annotations

import numpy as np


def as_sequences(
    A: list[float] | list[int] | np.ndarray,
    B: list[float] | list[int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert A, B to 1D NumPy arrays and validate equal length.

    Raises:
        ValueError: If len(A) != len(B) or either is empty.
    """
    a = np.atleast_1d(np.asarray(A, dtype=np.float64)).flatten()
    b = np.atleast_1d(np.asarray(B, dtype=np.float64)).flatten()
    if len(a) != len(b):
        raise ValueError(f"Sequences must have same length; got len(A)={len(a)}, len(B)={len(b)}")
    if len(a) == 0:
        raise ValueError("Sequences must be non-empty")
    return a, b


def length(A: np.ndarray, B: np.ndarray) -> int:
    """Return N = len(A) = len(B). Assumes already validated."""
    return len(A)
