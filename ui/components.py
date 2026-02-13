"""Pipeline editor and view tab components (design_document §2)."""

from __future__ import annotations

import streamlit as st

import core.pipeline  # noqa: F401  # register ops
from core.pipeline import REGISTRY

DEFAULT_PIPELINE = [
    {"op": "align", "params": {}},
    {"op": "map_product", "params": {}},
    {"op": "agg_sum", "params": {}},
]


def parse_sequence_text(text: str) -> list[float]:
    """Parse comma- or space-separated numbers into list of floats."""
    if not text or not text.strip():
        return []
    parts = text.replace(",", " ").split()
    return [float(x) for x in parts if x.strip()]


def sequence_editor(key_prefix: str, label: str, default: list[float]) -> list[float]:
    """Text input for sequence A or B; returns list of floats. Uses key_prefix for widget key."""
    default_str = ",".join(str(x) for x in default)
    raw = st.text_input(label, value=default_str, key=f"{key_prefix}_seq")
    try:
        return parse_sequence_text(raw)
    except ValueError:
        return default


def pipeline_builder(pipeline: list[dict], key_prefix: str) -> list[dict]:
    """Let user add/remove/reorder pipeline steps and edit params. Returns new pipeline list."""
    op_ids = sorted(REGISTRY.keys())
    if not op_ids:
        return pipeline

    new_steps = []
    for i, step in enumerate(pipeline):
        with st.container():
            col1, col2, col3 = st.columns([2, 2, 1])
            with col1:
                op_id = st.selectbox(
                    "Op",
                    op_ids,
                    index=op_ids.index(step["op"]) if step["op"] in op_ids else 0,
                    key=f"{key_prefix}_op_{i}",
                )
            with col2:
                params = step.get("params") or {}
                # Simple param edit: show JSON or key-value (for now show as text JSON)
                params_str = st.text_input("Params (JSON)", value=__params_to_str(params), key=f"{key_prefix}_params_{i}")
            with col3:
                if st.button("Remove", key=f"{key_prefix}_rm_{i}"):
                    continue  # skip appending this step
            try:
                p = __str_to_params(params_str)
            except Exception:
                p = params
            new_steps.append({"op": op_id, "params": p})
    if st.button("Add step", key=f"{key_prefix}_add"):
        new_steps.append({"op": op_ids[0], "params": {}})
    return new_steps if new_steps else pipeline


def __params_to_str(params: dict) -> str:
    if not params:
        return "{}"
    import json
    return json.dumps(params)


def __str_to_params(s: str) -> dict:
    if not s or not s.strip():
        return {}
    import json
    return json.loads(s)
