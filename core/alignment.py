"""Cyclic shifts and pairing (design_document §4).

For shift k: B_shift[i] = B[(i+k) % N], pairs[i] = (A[i], B_shift[i]).
"""

from __future__ import annotations

from typing import Any, TypedDict

import numpy as np


def align(
    A: np.ndarray,
    B: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute shifted B and index pairs for shift k.

    B_shift[i] = B[(i+k) % N], pairs[i] = (A[i], B_shift[i]).

    Returns:
        B_shift: shape (N,) same dtype as B
        pairs: shape (N, 2) with pairs[i] = (A[i], B_shift[i])
    """
    N = len(A)
    if N != len(B):
        raise ValueError(f"A and B must have same length; got {N} and {len(B)}")
    k = int(k) % N
    indices = (np.arange(N) + k) % N
    B_shift = np.asarray(B[indices])
    pairs = np.column_stack((A, B_shift))
    return B_shift, pairs


class Frame(TypedDict, total=False):
    """Pipeline frame (design_document §4). All arrays are 1D length N unless noted."""

    k: int
    N: int
    A: np.ndarray
    B: np.ndarray
    B_shift: np.ndarray
    pairs: np.ndarray  # (N, 2)
    vector: np.ndarray
    mask: np.ndarray  # boolean
    scalar: float | None
    graph: dict[str, Any] | None
    meta: dict[str, Any]


def create_frame(
    A: np.ndarray,
    B: np.ndarray,
    k: int,
) -> Frame:
    """Build initial frame from sequences A, B and shift k.

    Fills k, N, A, B, B_shift, pairs; vector zeros, mask all True, scalar/graph/meta default.
    """
    B_shift, pairs = align(A, B, k)
    N = len(A)
    return {
        "k": k,
        "N": N,
        "A": np.asarray(A),
        "B": np.asarray(B),
        "B_shift": B_shift,
        "pairs": pairs,
        "vector": np.zeros(N),
        "mask": np.ones(N, dtype=bool),
        "scalar": None,
        "graph": None,
        "meta": {},
    }
