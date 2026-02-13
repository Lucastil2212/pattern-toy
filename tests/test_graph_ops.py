"""Tests for core.ops.graph_ops (design_document §5E)."""
import numpy as np
import pytest

from core.alignment import create_frame
from core.pipeline import run_pipeline


def test_graph_from_vector_adjacent():
    frame = create_frame(np.array([1.0, 2.0, 3.0]), np.zeros(3), 0)
    frame["vector"] = np.array([10.0, 20.0, 30.0])
    result = run_pipeline(frame, [{"op": "graph_from_vector", "params": {"edges": "adjacent"}}])
    g = result["graph"]
    assert len(g["nodes"]) == 3
    assert g["nodes"][0]["id"] == "i0" and g["nodes"][0]["value"] == 10.0
    assert len(g["edges"]) == 2  # (0,1), (1,2)
    assert g["edges"][0]["weight"] == 15.0  # (10+20)/2


def test_graph_from_vector_all_pairs():
    frame = create_frame(np.array([1.0, 2.0]), np.zeros(2), 0)
    frame["vector"] = np.array([5.0, 10.0])
    result = run_pipeline(frame, [{"op": "graph_from_vector", "params": {"edges": "all_pairs"}}])
    assert len(result["graph"]["edges"]) == 1
    assert result["graph"]["edges"][0]["weight"] == 5.0
