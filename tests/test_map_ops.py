"""Tests for core.ops.map_ops (design_document §5A)."""
import numpy as np
import pytest

from core.alignment import create_frame
from core.pipeline import run_pipeline


def test_map_product():
    A = np.array([1.0, 2.0, 4.0])
    B = np.array([3.0, 9.0, 6.0])
    frame = create_frame(A, B, 0)  # pairs: (1,3), (2,9), (4,6)
    result = run_pipeline(frame, [{"op": "map_product", "params": {}}])
    np.testing.assert_array_almost_equal(result["vector"], [3.0, 18.0, 24.0])


def test_map_sum():
    A = np.array([1.0, 2.0])
    B = np.array([10.0, 20.0])
    frame = create_frame(A, B, 0)
    result = run_pipeline(frame, [{"op": "map_sum", "params": {}}])
    np.testing.assert_array_almost_equal(result["vector"], [11.0, 22.0])


def test_map_diff():
    A = np.array([5.0, 8.0])
    B = np.array([3.0, 1.0])
    frame = create_frame(A, B, 0)
    result = run_pipeline(frame, [{"op": "map_diff", "params": {}}])
    np.testing.assert_array_almost_equal(result["vector"], [2.0, 7.0])


def test_map_mod():
    A = np.array([1.0, 2.0, 3.0])
    B = np.array([2.0, 3.0, 4.0])  # sum = 3, 5, 7
    frame = create_frame(A, B, 0)
    result = run_pipeline(frame, [{"op": "map_mod", "params": {"m": 4}}])
    np.testing.assert_array_almost_equal(result["vector"], [3.0, 1.0, 3.0])  # 3%4=3, 5%4=1, 7%4=3


def test_map_mod_missing_m_raises():
    frame = create_frame(np.array([1.0]), np.array([2.0]), 0)
    with pytest.raises(ValueError, match=r"params\['m'\]"):
        run_pipeline(frame, [{"op": "map_mod", "params": {}}])


def test_map_product_after_shift():
    """Product with k=1: B_shift = [9,6,3], pairs (1,9),(2,6),(4,3)."""
    A = np.array([1.0, 2.0, 4.0])
    B = np.array([3.0, 9.0, 6.0])
    frame = create_frame(A, B, 1)
    result = run_pipeline(frame, [{"op": "map_product", "params": {}}])
    np.testing.assert_array_almost_equal(result["vector"], [9.0, 12.0, 12.0])
