"""Tests for core.ops.transforms (design_document §5D)."""
import numpy as np
import pytest

from core.alignment import create_frame
from core.pipeline import run_pipeline


def test_transform_normalize_zscore():
    frame = create_frame(np.array([1.0, 2.0, 3.0]), np.zeros(3), 0)
    frame["vector"] = np.array([1.0, 2.0, 3.0])
    result = run_pipeline(frame, [{"op": "transform_normalize", "params": {"mode": "zscore"}}])
    v = result["vector"]
    np.testing.assert_almost_equal(np.mean(v), 0.0)
    np.testing.assert_almost_equal(np.std(v), 1.0)


def test_transform_normalize_minmax():
    frame = create_frame(np.array([1.0, 2.0]), np.zeros(2), 0)
    frame["vector"] = np.array([10.0, 30.0])
    result = run_pipeline(frame, [{"op": "transform_normalize", "params": {"mode": "minmax"}}])
    np.testing.assert_array_almost_equal(result["vector"], [0.0, 1.0])


def test_transform_normalize_bad_mode_raises():
    frame = create_frame(np.array([1.0]), np.array([1.0]), 0)
    frame["vector"] = np.array([1.0])
    with pytest.raises(ValueError, match="zscore.*minmax"):
        run_pipeline(frame, [{"op": "transform_normalize", "params": {"mode": "other"}}])


def test_transform_smooth():
    frame = create_frame(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), np.zeros(5), 0)
    frame["vector"] = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    result = run_pipeline(frame, [{"op": "transform_smooth", "params": {"window": 3}}])
    assert len(result["vector"]) == 5
    assert result["vector"][2] == pytest.approx(3.0)


def test_transform_smooth_window_one():
    frame = create_frame(np.array([1.0, 2.0]), np.zeros(2), 0)
    frame["vector"] = np.array([3.0, 5.0])
    result = run_pipeline(frame, [{"op": "transform_smooth", "params": {"window": 1}}])
    np.testing.assert_array_almost_equal(result["vector"], [3.0, 5.0])


def test_transform_fft_mag_same_length():
    frame = create_frame(np.array([1.0, 2.0, 3.0, 4.0]), np.zeros(4), 0)
    frame["vector"] = np.array([1.0, 0.0, 1.0, 0.0])
    result = run_pipeline(frame, [{"op": "transform_fft_mag", "params": {}}])
    assert len(result["vector"]) == 4
    assert result["vector"][0] > 0


def test_transform_rank():
    frame = create_frame(np.array([1.0, 2.0, 3.0]), np.zeros(3), 0)
    frame["vector"] = np.array([30.0, 10.0, 20.0])  # ranks 3, 1, 2
    result = run_pipeline(frame, [{"op": "transform_rank", "params": {}}])
    np.testing.assert_array_almost_equal(result["vector"], [3.0, 1.0, 2.0])


def test_transform_rank_ties():
    frame = create_frame(np.array([1.0, 2.0, 3.0]), np.zeros(3), 0)
    frame["vector"] = np.array([10.0, 20.0, 10.0])  # ranks 1.5, 3, 1.5
    result = run_pipeline(frame, [{"op": "transform_rank", "params": {}}])
    np.testing.assert_array_almost_equal(result["vector"], [1.5, 3.0, 1.5])


def test_transform_diff1():
    frame = create_frame(np.array([1.0, 2.0, 3.0]), np.zeros(3), 0)
    frame["vector"] = np.array([5.0, 10.0, 12.0])
    result = run_pipeline(frame, [{"op": "transform_diff1", "params": {}}])
    np.testing.assert_array_almost_equal(result["vector"], [0.0, 5.0, 2.0])


def test_transform_cumsum():
    frame = create_frame(np.array([1.0, 2.0, 3.0]), np.zeros(3), 0)
    frame["vector"] = np.array([1.0, 2.0, 3.0])
    result = run_pipeline(frame, [{"op": "transform_cumsum", "params": {}}])
    np.testing.assert_array_almost_equal(result["vector"], [1.0, 3.0, 6.0])
