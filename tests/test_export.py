"""Tests for render.export (design_document §7)."""
import json
import tempfile
from pathlib import Path

import pytest

# Ensure we're in project root for imports
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.session import save_state, load_state


def test_load_state_returns_expected_keys():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump({"A": [1, 2], "B": [3, 4], "k": 0, "pipeline": []}, f)
        path = f.name
    try:
        state = load_state(path)
        assert "A" in state and "B" in state and "k" in state and "pipeline" in state
        assert state["A"] == [1, 2] and state["B"] == [3, 4]
    finally:
        Path(path).unlink(missing_ok=True)


def test_compute_sweep_data_integration():
    """Export module can load session and compute sweep data (no Manim run)."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        save_state(
            f.name,
            A=[1.0, 2.0],
            B=[3.0, 4.0],
            k=0,
            pipeline=[
                {"op": "align", "params": {}},
                {"op": "map_product", "params": {}},
                {"op": "agg_sum", "params": {}},
            ],
        )
        path = f.name
    try:
        from render.export import compute_sweep_data
        data = compute_sweep_data(path)
        assert data["N"] == 2
        assert len(data["scan"]) == 2
        assert len(data["heatmap"]) == 2
        assert data["scan"][0] == 1*3 + 2*4  # 11.0
    finally:
        Path(path).unlink(missing_ok=True)
