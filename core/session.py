"""Save/load session JSON (design_document §8)."""

from __future__ import annotations

import json
from pathlib import Path


def save_state(
    path: str | Path,
    *,
    A: list[float],
    B: list[float],
    k: int,
    pipeline: list[dict],
    viz: dict | None = None,
) -> None:
    """Write session to JSON file."""
    payload = {
        "A": A,
        "B": B,
        "k": k,
        "pipeline": pipeline,
        "viz": viz or {},
    }
    Path(path).write_text(json.dumps(payload, indent=2))


def load_state(path: str | Path) -> dict:
    """Read session from JSON file. Returns dict with A, B, k, pipeline, viz."""
    data = json.loads(Path(path).read_text())
    return {
        "A": data.get("A", [1, 2, 4, 8, 7, 5]),
        "B": data.get("B", [3, 9, 6, 6, 9, 3]),
        "k": data.get("k", 0),
        "pipeline": data.get("pipeline", []),
        "viz": data.get("viz", {}),
    }
