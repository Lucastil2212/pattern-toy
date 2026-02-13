"""Tests for core.sequences (design_document §4)."""
import numpy as np
import pytest

from core.sequences import as_sequences, length


def test_as_sequences_equal_length():
    A, B = as_sequences([1, 2, 3], [4, 5, 6])
    assert A.shape == (3,) and B.shape == (3,)
    np.testing.assert_array_equal(A, [1, 2, 3])
    np.testing.assert_array_equal(B, [4, 5, 6])


def test_as_sequences_float():
    A, B = as_sequences([1.0, 2.0], [3.0, 4.0])
    assert A.dtype == np.float64
    np.testing.assert_array_equal(A, [1, 2])


def test_as_sequences_mismatch_raises():
    with pytest.raises(ValueError, match="same length"):
        as_sequences([1, 2], [1, 2, 3])


def test_as_sequences_empty_raises():
    with pytest.raises(ValueError, match="non-empty"):
        as_sequences([], [])


def test_length():
    A, B = as_sequences([1, 2, 4, 8], [3, 9, 6, 6])
    assert length(A, B) == 4
