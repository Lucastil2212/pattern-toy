"""Transforms: vector -> vector (design_document §5D)."""

from __future__ import annotations

from typing import Callable

import numpy as np

from core.alignment import Frame


def apply_transform_normalize(frame: Frame, params: dict) -> Frame:
    """Normalize vector: z-score or minmax. params['mode']: 'zscore' (default) or 'minmax'."""
    mode = params.get("mode", "zscore")
    out = dict(frame)
    v = np.asarray(out["vector"], dtype=np.float64)
    if mode == "zscore":
        m, s = np.mean(v), np.std(v)
        out["vector"] = (v - m) / s if s > 0 else np.zeros_like(v)
    elif mode == "minmax":
        lo, hi = np.min(v), np.max(v)
        out["vector"] = (v - lo) / (hi - lo) if hi > lo else np.zeros_like(v)
    else:
        raise ValueError(f"transform_normalize mode must be 'zscore' or 'minmax'; got {mode!r}")
    return out


def apply_transform_smooth(frame: Frame, params: dict) -> Frame:
    """Moving average over vector. params['window'] (int, default 3). Boundary: same-length, pad with edge values."""
    window = int(params.get("window", 3))
    if window < 1:
        raise ValueError("transform_smooth requires window >= 1")
    out = dict(frame)
    v = np.asarray(out["vector"], dtype=np.float64)
    N = len(v)
    if N == 0:
        return out
    half = window // 2
    padded = np.pad(v, (half, window - 1 - half), mode="edge")
    out["vector"] = np.convolve(padded, np.ones(window) / window, mode="valid")
    return out


def apply_transform_fft_mag(frame: Frame, params: dict) -> Frame:
    """Replace vector with magnitude spectrum (abs(FFT)); same length N."""
    out = dict(frame)
    v = np.asarray(out["vector"], dtype=np.float64)
    N = len(v)
    spectrum = np.fft.fft(v)
    out["vector"] = np.abs(spectrum).astype(np.float64)
    return out


def apply_transform_rank(frame: Frame, params: dict) -> Frame:
    """Replace vector with ranks (1-based, average for ties). Same length."""
    out = dict(frame)
    v = np.asarray(out["vector"])
    order = np.argsort(v)
    # raw ranks 1..n by sort order
    raw = np.empty(len(v), dtype=np.float64)
    raw[order] = np.arange(1, len(v) + 1, dtype=np.float64)
    # group by value and assign average rank per group
    ranks = np.empty(len(v), dtype=np.float64)
    i = 0
    while i < len(v):
        val = v[order[i]]
        j = i
        while j < len(v) and v[order[j]] == val:
            j += 1
        avg = np.mean(raw[order[i:j]])
        for k in range(i, j):
            ranks[order[k]] = avg
        i = j
    out["vector"] = ranks
    return out


def apply_transform_diff1(frame: Frame, params: dict) -> Frame:
    """First difference: out[0]=0, out[i]=vector[i]-vector[i-1] for i>=1. Same length."""
    out = dict(frame)
    v = np.asarray(out["vector"], dtype=np.float64)
    d = np.diff(v)
    out["vector"] = np.concatenate([[0.0], d]).astype(np.float64)
    return out


def apply_transform_cumsum(frame: Frame, params: dict) -> Frame:
    """Cumulative sum of vector. Same length."""
    out = dict(frame)
    out["vector"] = np.cumsum(np.asarray(out["vector"], dtype=np.float64))
    return out


def apply_transform_power(frame: Frame, params: dict) -> Frame:
    """Element-wise power: vector ** p. params['p'] (default 2)."""
    p = float(params.get("p", 2))
    out = dict(frame)
    out["vector"] = np.power(np.asarray(out["vector"], dtype=np.float64), p)
    return out


def apply_transform_mod(frame: Frame, params: dict) -> Frame:
    """Element-wise mod: vector % m. params['m'] required."""
    m = params.get("m")
    if m is None:
        raise ValueError("transform_mod requires params['m']")
    m = float(m)
    out = dict(frame)
    out["vector"] = np.fmod(np.asarray(out["vector"], dtype=np.float64), m)
    return out


def apply_transform_abs(frame: Frame, params: dict) -> Frame:
    """Element-wise absolute value."""
    out = dict(frame)
    out["vector"] = np.abs(np.asarray(out["vector"], dtype=np.float64))
    return out


def register_all(register: Callable[[str, Callable[[Frame, dict], Frame]], None]) -> None:
    """Register transform ops with the pipeline registry."""
    register("transform_normalize", apply_transform_normalize)
    register("transform_smooth", apply_transform_smooth)
    register("transform_fft_mag", apply_transform_fft_mag)
    register("transform_rank", apply_transform_rank)
    register("transform_diff1", apply_transform_diff1)
    register("transform_cumsum", apply_transform_cumsum)
    register("transform_power", apply_transform_power)
    register("transform_mod", apply_transform_mod)
    register("transform_abs", apply_transform_abs)
