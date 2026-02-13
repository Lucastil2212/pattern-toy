"""Tests for core.ops.agg_ops (design_document §5C)."""
import numpy as np
import pytest

from core.alignment import create_frame
from core.pipeline import run_pipeline


def test_agg_sum():
    A = np.array([1.0, 2.0, 4.0])
    B = np.array([3.0, 9.0, 6.0])
    pipeline = [
        {"op": "map_product", "params": {}},
        {"op": "agg_sum", "params": {}},
    ]
    frame = create_frame(A, B, 0)
    result = run_pipeline(frame, pipeline)
    assert result["scalar"] == 3 + 18 + 24  # 45.0


def test_agg_mean():
    frame = create_frame(np.array([1.0, 2.0]), np.array([3.0, 4.0]), 0)
    frame["vector"] = np.array([10.0, 20.0])
    result = run_pipeline(frame, [{"op": "agg_mean", "params": {}}])
    assert result["scalar"] == 15.0


def test_agg_entropy_uniform():
    """Uniform distribution over bins -> max entropy."""
    rng = np.random.default_rng(42)
    frame = create_frame(np.arange(100.0), np.zeros(100), 0)
    frame["vector"] = rng.uniform(0, 1, 100)
    result = run_pipeline(frame, [{"op": "agg_entropy", "params": {"bins": 10}}])
    assert result["scalar"] > 2.0 and result["scalar"] <= np.log2(10)


def test_agg_entropy_constant():
    """Constant vector -> zero entropy."""
    frame = create_frame(np.array([1.0, 2.0, 3.0]), np.zeros(3), 0)
    frame["vector"] = np.array([5.0, 5.0, 5.0])
    result = run_pipeline(frame, [{"op": "agg_entropy", "params": {"bins": 5}}])
    assert result["scalar"] == 0.0


def test_agg_sum_respects_mask():
    frame = create_frame(np.array([1.0, 2.0, 3.0]), np.zeros(3), 0)
    frame["vector"] = np.array([10.0, 20.0, 30.0])
    frame["mask"] = np.array([True, False, True])
    result = run_pipeline(frame, [{"op": "agg_sum", "params": {}}])
    assert result["scalar"] == 40.0  # 10 + 30


def test_agg_entropy_bins_raises():
    frame = create_frame(np.array([1.0]), np.array([2.0]), 0)
    frame["vector"] = np.array([1.0])
    with pytest.raises(ValueError, match="bins >= 2"):
        run_pipeline(frame, [{"op": "agg_entropy", "params": {"bins": 1}}])
