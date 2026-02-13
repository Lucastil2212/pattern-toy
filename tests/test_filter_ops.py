"""Tests for core.ops.filter_ops (design_document §5B)."""
import numpy as np
import pytest

from core.alignment import create_frame
from core.pipeline import run_pipeline


def test_filter_threshold():
    frame = create_frame(np.array([1.0, 2.0, 3.0, 4.0]), np.zeros(4), 0)
    frame["vector"] = np.array([1.0, 5.0, 3.0, 7.0])
    result = run_pipeline(frame, [{"op": "filter_threshold", "params": {"t": 4}}])
    np.testing.assert_array_equal(result["mask"], [False, True, False, True])


def test_filter_threshold_above_false():
    frame = create_frame(np.array([1.0, 2.0]), np.array([1.0, 2.0]), 0)
    frame["vector"] = np.array([2.0, 5.0])
    result = run_pipeline(frame, [{"op": "filter_threshold", "params": {"t": 4, "above": False}}])
    np.testing.assert_array_equal(result["mask"], [True, False])


def test_filter_threshold_missing_t_raises():
    frame = create_frame(np.array([1.0]), np.array([1.0]), 0)
    frame["vector"] = np.array([1.0])
    with pytest.raises(ValueError, match=r"params\['t'\]"):
        run_pipeline(frame, [{"op": "filter_threshold", "params": {}}])


def test_filter_top_k():
    frame = create_frame(np.array([1.0, 2.0, 3.0, 4.0]), np.zeros(4), 0)
    frame["vector"] = np.array([10.0, 30.0, 20.0, 40.0])  # top 2: indices 1, 3 (30, 40)
    result = run_pipeline(frame, [{"op": "filter_top_k", "params": {"k": 2}}])
    assert np.sum(result["mask"]) == 2
    assert result["mask"][3]  # 40 is max
    assert result["mask"][1]  # 30 is second


def test_filter_top_k_zero():
    frame = create_frame(np.array([1.0, 2.0]), np.zeros(2), 0)
    frame["vector"] = np.array([1.0, 2.0])
    result = run_pipeline(frame, [{"op": "filter_top_k", "params": {"k": 0}}])
    np.testing.assert_array_equal(result["mask"], [False, False])


def test_filter_bandpass():
    frame = create_frame(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), np.zeros(5), 0)
    frame["vector"] = np.array([1.0, 5.0, 3.0, 7.0, 4.0])
    result = run_pipeline(frame, [{"op": "filter_bandpass", "params": {"lo": 2, "hi": 5}}])
    np.testing.assert_array_equal(result["mask"], [False, True, True, False, True])


def test_filter_bandpass_missing_raises():
    frame = create_frame(np.array([1.0]), np.array([1.0]), 0)
    frame["vector"] = np.array([1.0])
    with pytest.raises(ValueError, match="lo.*hi"):
        run_pipeline(frame, [{"op": "filter_bandpass", "params": {}}])


def test_filter_runs():
    frame = create_frame(np.array([1.0] * 6), np.zeros(6), 0)
    frame["vector"] = np.array([1.0, 1.0, 2.0, 2.0, 2.0, 3.0])  # runs at 0, 2, 5
    result = run_pipeline(frame, [{"op": "filter_runs", "params": {}}])
    np.testing.assert_array_equal(result["mask"], [True, False, True, False, False, True])


def test_filter_runs_single():
    frame = create_frame(np.array([1.0]), np.array([1.0]), 0)
    frame["vector"] = np.array([7.0])
    result = run_pipeline(frame, [{"op": "filter_runs", "params": {}}])
    np.testing.assert_array_equal(result["mask"], [True])
