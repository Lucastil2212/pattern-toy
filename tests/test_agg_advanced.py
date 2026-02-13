"""Tests for agg_run_count and agg_peakiness."""
import numpy as np
import pytest

from core.alignment import create_frame
from core.pipeline import run_pipeline


def test_agg_run_count():
    frame = create_frame(np.array([1.0, 2.0, 3.0, 4.0]), np.zeros(4), 0)
    frame["vector"] = np.array([1.0, 2.0, 3.0, 4.0])
    frame["mask"] = np.array([True, True, False, True])  # runs: 0-1, 3
    result = run_pipeline(frame, [{"op": "agg_run_count", "params": {}}])
    assert result["scalar"] == 2.0


def test_agg_peakiness():
    frame = create_frame(np.array([1.0, 2.0, 3.0]), np.zeros(3), 0)
    frame["vector"] = np.array([1.0, 2.0, 3.0])  # mean=2, max=3 -> 1.5
    result = run_pipeline(frame, [{"op": "agg_peakiness", "params": {}}])
    assert result["scalar"] == 1.5
