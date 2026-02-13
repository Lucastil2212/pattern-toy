"""Filter ops: threshold, top_k, bandpass, runs (design_document §5B).

Each modifies frame["mask"] (and optionally vector) based on frame["vector"].
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from core.alignment import Frame


def apply_filter_threshold(frame: Frame, params: dict) -> Frame:
    """Mask = True where vector > t. params['t'] required; optional 'above' (default True)."""
    t = params.get("t")
    if t is None:
        raise ValueError("filter_threshold requires params['t']")
    t = float(t)
    above = params.get("above", True)
    out = dict(frame)
    vec = np.asarray(out["vector"])
    if above:
        out["mask"] = vec > t
    else:
        out["mask"] = vec <= t
    return out


def apply_filter_top_k(frame: Frame, params: dict) -> Frame:
    """Mask = True for indices with top k largest vector values. params['k'] required."""
    k = params.get("k")
    if k is None:
        raise ValueError("filter_top_k requires params['k']")
    k = int(k)
    out = dict(frame)
    vec = np.asarray(out["vector"])
    N = len(vec)
    k = min(max(0, k), N)
    if k == 0:
        out["mask"] = np.zeros(N, dtype=bool)
        return out
    # indices of top k by value (largest first)
    idx = np.argpartition(-vec, k - 1)[:k]
    mask = np.zeros(N, dtype=bool)
    mask[idx] = True
    out["mask"] = mask
    return out


def apply_filter_bandpass(frame: Frame, params: dict) -> Frame:
    """Mask = True where lo <= vector <= hi. params['lo'] and 'hi' required."""
    lo = params.get("lo")
    hi = params.get("hi")
    if lo is None or hi is None:
        raise ValueError("filter_bandpass requires params['lo'] and params['hi']")
    lo, hi = float(lo), float(hi)
    out = dict(frame)
    vec = np.asarray(out["vector"])
    out["mask"] = (vec >= lo) & (vec <= hi)
    return out


def apply_filter_runs(frame: Frame, params: dict) -> Frame:
    """Mask = True at the first index of each run (run = contiguous equal values)."""
    out = dict(frame)
    vec = np.asarray(out["vector"])
    N = len(vec)
    if N == 0:
        out["mask"] = np.zeros(0, dtype=bool)
        return out
    # run starts: first element, or where value differs from previous
    run_start = np.ones(N, dtype=bool)
    run_start[1:] = vec[1:] != vec[:-1]
    out["mask"] = run_start
    return out


def register_all(register: Callable[[str, Callable[[Frame, dict], Frame]], None]) -> None:
    """Register filter ops with the pipeline registry."""
    register("filter_threshold", apply_filter_threshold)
    register("filter_top_k", apply_filter_top_k)
    register("filter_bandpass", apply_filter_bandpass)
    register("filter_runs", apply_filter_runs)
