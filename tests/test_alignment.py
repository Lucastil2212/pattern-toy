"""Tests for core.alignment (design_document §4)."""
import numpy as np
import pytest

from core.alignment import align, create_frame


def test_align_k0():
    A = np.array([1.0, 2.0, 4.0])
    B = np.array([3.0, 9.0, 6.0])
    B_shift, pairs = align(A, B, 0)
    np.testing.assert_array_equal(B_shift, [3, 9, 6])
    np.testing.assert_array_equal(pairs, [[1, 3], [2, 9], [4, 6]])


def test_align_k1():
    A = np.array([1.0, 2.0, 4.0])
    B = np.array([3.0, 9.0, 6.0])
    B_shift, pairs = align(A, B, 1)
    # B_shift[i] = B[(i+1)%3] -> B[1], B[2], B[0]
    np.testing.assert_array_equal(B_shift, [9, 6, 3])
    np.testing.assert_array_equal(pairs, [[1, 9], [2, 6], [4, 3]])


def test_align_k_wraps():
    A = np.array([1, 2, 4, 8])
    B = np.array([3, 9, 6, 6])
    B_shift, pairs = align(A, B, 2)
    # B_shift = B[2], B[3], B[0], B[1]
    np.testing.assert_array_equal(B_shift, [6, 6, 3, 9])
    np.testing.assert_array_equal(pairs[:, 0], A)
    np.testing.assert_array_equal(pairs[:, 1], B_shift)


def test_align_mismatch_raises():
    A = np.array([1, 2])
    B = np.array([1, 2, 3])
    with pytest.raises(ValueError, match="same length"):
        align(A, B, 0)


def test_create_frame_has_all_fields():
    A = np.array([1.0, 2.0, 4.0])
    B = np.array([3.0, 9.0, 6.0])
    frame = create_frame(A, B, 1)
    assert frame["k"] == 1
    assert frame["N"] == 3
    np.testing.assert_array_equal(frame["A"], A)
    np.testing.assert_array_equal(frame["B"], B)
    np.testing.assert_array_equal(frame["B_shift"], [9, 6, 3])
    assert frame["vector"].shape == (3,)
    assert frame["mask"].shape == (3,) and frame["mask"].dtype == bool
    assert frame["scalar"] is None
    assert frame["graph"] is None
    assert frame["meta"] == {}
