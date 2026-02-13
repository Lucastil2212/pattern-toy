"""Aggregators: vector -> scalar (design_document §5C)."""

from __future__ import annotations

from typing import Callable

import numpy as np

from core.alignment import Frame


def _masked_vector(frame: Frame) -> np.ndarray:
    """Return vector restricted to mask (if present), else full vector."""
    vec = frame["vector"]
    mask = frame.get("mask")
    if mask is not None and len(mask) == len(vec):
        return np.asarray(vec[mask])
    return np.asarray(vec)


def apply_agg_sum(frame: Frame, params: dict) -> Frame:
    """scalar = sum of vector (over masked indices if mask present)."""
    out = dict(frame)
    out["scalar"] = float(np.sum(_masked_vector(frame)))
    return out


def apply_agg_mean(frame: Frame, params: dict) -> Frame:
    """scalar = mean of vector (over masked indices if mask present)."""
    out = dict(frame)
    v = _masked_vector(frame)
    out["scalar"] = float(np.mean(v)) if len(v) > 0 else float("nan")
    return out


def apply_agg_entropy(frame: Frame, params: dict) -> Frame:
    """scalar = entropy over discretized bins. params['bins'] (default 10)."""
    bins = int(params.get("bins", 10))
    if bins < 2:
        raise ValueError("agg_entropy requires bins >= 2")

    v = _masked_vector(frame)
    if len(v) == 0:
        out = dict(frame)
        out["scalar"] = float("nan")
        return out

    hist, _ = np.histogram(v, bins=bins)
    p = hist / hist.sum()
    p = p[p > 0]
    entropy = -np.sum(p * np.log2(p))
    out = dict(frame)
    out["scalar"] = float(entropy)
    return out


def apply_agg_run_count(frame: Frame, params: dict) -> Frame:
    """scalar = number of runs of True in mask (contiguous True blocks). Uses frame['mask']."""
    out = dict(frame)
    mask = frame.get("mask")
    if mask is None or len(mask) == 0:
        out["scalar"] = 0.0
        return out
    mask = np.asarray(mask)
    run_starts = np.zeros(len(mask), dtype=bool)
    run_starts[0] = bool(mask[0])
    run_starts[1:] = mask[1:] & ~mask[:-1]
    out["scalar"] = float(np.sum(run_starts))
    return out


def apply_agg_peakiness(frame: Frame, params: dict) -> Frame:
    """scalar = max / mean (vector). High when one value dominates."""
    out = dict(frame)
    v = _masked_vector(frame)
    if len(v) == 0:
        out["scalar"] = float("nan")
        return out
    m = np.mean(v)
    out["scalar"] = float(np.max(v) / m) if m and m != 0 else float("nan")
    return out


def register_all(register: Callable[[str, Callable[[Frame, dict], Frame]], None]) -> None:
    """Register agg ops with the pipeline registry."""
    register("agg_sum", apply_agg_sum)
    register("agg_mean", apply_agg_mean)
    register("agg_entropy", apply_agg_entropy)
    register("agg_run_count", apply_agg_run_count)
    register("agg_peakiness", apply_agg_peakiness)
