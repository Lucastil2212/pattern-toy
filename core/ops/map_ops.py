"""Map ops: product, sum, diff, mod (design_document §5A).

Each reads frame["pairs"] (N,2), writes frame["vector"] (N,).
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from core.alignment import Frame


def _apply_map(frame: Frame, params: dict, fn: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> Frame:
    """Apply pairwise fn(a, b) to pairs; write result to vector."""
    out = dict(frame)
    pairs = out["pairs"]
    a, b = pairs[:, 0], pairs[:, 1]
    out["vector"] = np.asarray(fn(a, b), dtype=np.float64)
    return out


def apply_product(frame: Frame, params: dict) -> Frame:
    """v_i = A_i * B_shift_i."""
    return _apply_map(frame, params, lambda a, b: a * b)


def apply_sum(frame: Frame, params: dict) -> Frame:
    """v_i = A_i + B_shift_i."""
    return _apply_map(frame, params, lambda a, b: a + b)


def apply_diff(frame: Frame, params: dict) -> Frame:
    """v_i = A_i - B_shift_i."""
    return _apply_map(frame, params, lambda a, b: a - b)


def apply_mod(frame: Frame, params: dict) -> Frame:
    """v_i = (A_i + B_shift_i) mod m. params["m"] required."""
    m = params.get("m")
    if m is None:
        raise ValueError("map_mod requires params['m']")
    m = float(m)
    if m <= 0:
        raise ValueError("map_mod requires m > 0")

    out = dict(frame)
    pairs = out["pairs"]
    out["vector"] = np.fmod(pairs[:, 0] + pairs[:, 1], m)
    return out


def register_all(register: Callable[[str, Callable[[Frame, dict], Frame]], None]) -> None:
    """Register map ops with the pipeline registry."""
    register("map_product", apply_product)
    register("map_sum", apply_sum)
    register("map_diff", apply_diff)
    register("map_mod", apply_mod)
