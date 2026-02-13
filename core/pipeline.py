"""Pipeline definition and execution (design_document §4–5).

Pipeline = list of ops; each op has id, params, and apply(frame, params) -> frame.
"""

from __future__ import annotations

from typing import Callable, Protocol

from core.alignment import Frame


class Op(Protocol):
    """Operation interface: id, name, params, apply(frame, params) -> frame."""

    id: str
    name: str

    def __call__(self, frame: Frame, params: dict) -> Frame:
        ...


# Registry: op_id -> callable(frame, params) -> frame
REGISTRY: dict[str, Callable[[Frame, dict], Frame]] = {}


def register(op_id: str, apply_fn: Callable[[Frame, dict], Frame]) -> None:
    """Register an operation by id for pipeline execution."""
    REGISTRY[op_id] = apply_fn


def run_pipeline(initial_frame: Frame, pipeline: list[dict]) -> Frame:
    """Execute op chain on frame. Each step is {"op": "<id>", "params": {...}}.

    Returns the frame after applying all operations in order.
    Raises KeyError if an op id is not registered.
    """
    frame = dict(initial_frame)
    for step in pipeline:
        op_id = step.get("op")
        if op_id is None:
            raise ValueError("Pipeline step must have 'op' key")
        params = step.get("params") or {}
        if op_id not in REGISTRY:
            raise KeyError(f"Unknown op: {op_id}")
        frame = REGISTRY[op_id](frame, params)
    return frame


def _identity(frame: Frame, params: dict) -> Frame:
    """No-op for tests and placeholder align step."""
    return frame


# Built-in: "align" is a no-op when frame already has alignment (create_frame does it)
register("align", _identity)

# Register ops from plugins (avoids circular import; ops do not import pipeline)
from core.ops import map_ops  # noqa: E402
from core.ops import agg_ops  # noqa: E402
from core.ops import filter_ops  # noqa: E402
from core.ops import transforms  # noqa: E402
from core.ops import graph_ops  # noqa: E402

map_ops.register_all(register)
agg_ops.register_all(register)
filter_ops.register_all(register)
transforms.register_all(register)
graph_ops.register_all(register)
