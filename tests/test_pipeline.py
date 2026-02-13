"""Tests for core.pipeline (design_document §4–5)."""
import numpy as np
import pytest

from core.alignment import create_frame
from core.pipeline import register, run_pipeline, REGISTRY


def test_run_pipeline_empty():
    A = np.array([1.0, 2.0])
    B = np.array([3.0, 4.0])
    frame = create_frame(A, B, 0)
    result = run_pipeline(frame, [])
    assert result is not frame
    assert result["k"] == frame["k"]
    assert result["N"] == frame["N"]
    np.testing.assert_array_equal(result["pairs"], frame["pairs"])


def test_run_pipeline_align_noop():
    A = np.array([1.0, 2.0])
    B = np.array([3.0, 4.0])
    frame = create_frame(A, B, 0)
    result = run_pipeline(frame, [{"op": "align", "params": {}}])
    assert result["k"] == 0
    assert result["N"] == 2
    np.testing.assert_array_equal(result["vector"], frame["vector"])


def test_run_pipeline_unknown_op_raises():
    frame = create_frame(np.array([1.0]), np.array([2.0]), 0)
    with pytest.raises(KeyError, match="Unknown op"):
        run_pipeline(frame, [{"op": "nonexistent", "params": {}}])


def test_run_pipeline_step_without_op_raises():
    frame = create_frame(np.array([1.0]), np.array([2.0]), 0)
    with pytest.raises(ValueError, match="'op'"):
        run_pipeline(frame, [{"params": {}}])


def test_run_pipeline_chains_ops():
    """Custom op that sets scalar; verify it runs and result is passed through."""
    def set_scalar(frame, params):
        out = dict(frame)
        out["scalar"] = params.get("value", 0.0)
        return out

    register("test_set_scalar", set_scalar)
    try:
        frame = create_frame(np.array([1.0]), np.array([2.0]), 0)
        result = run_pipeline(frame, [
            {"op": "align", "params": {}},
            {"op": "test_set_scalar", "params": {"value": 42.0}},
        ])
        assert result["scalar"] == 42.0
    finally:
        REGISTRY.pop("test_set_scalar", None)
