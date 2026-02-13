"""Graph ops: vector/pairs -> graph (design_document §5E).

Output format: frame["graph"] = {nodes: [{id, label, value}, ...], edges: [{src, dst, weight}, ...]}.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from core.alignment import Frame


def apply_graph_from_vector(frame: Frame, params: dict) -> Frame:
    """Build graph: one node per index, edges between adjacent indices.

    Node value = vector[i]. Edge (i, i+1) weight = mean(vector[i], vector[i+1]).
    params['edges']: 'adjacent' (default) or 'all_pairs' (upper triangle, weight = abs diff).
    """
    out = dict(frame)
    vec = np.asarray(out["vector"])
    N = len(vec)
    nodes = [{"id": f"i{i}", "label": str(i), "value": float(vec[i])} for i in range(N)]
    edges = []
    mode = params.get("edges", "adjacent")
    if mode == "adjacent":
        for i in range(N - 1):
            w = float((vec[i] + vec[i + 1]) / 2)
            edges.append({"src": f"i{i}", "dst": f"i{i+1}", "weight": w})
    else:
        for i in range(N):
            for j in range(i + 1, N):
                w = float(np.abs(vec[i] - vec[j]))
                edges.append({"src": f"i{i}", "dst": f"i{j}", "weight": w})
    out["graph"] = {"nodes": nodes, "edges": edges}
    return out


def register_all(register: Callable[[str, Callable[[Frame, dict], Frame]], None]) -> None:
    """Register graph ops with the pipeline registry."""
    register("graph_from_vector", apply_graph_from_vector)
