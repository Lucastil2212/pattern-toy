"""Interactive explorer (design_document §2, §6)."""

from __future__ import annotations

import streamlit as st

import core.pipeline  # noqa: F401  # register ops
from core.alignment import create_frame
from core.pipeline import run_pipeline
from core.sequences import as_sequences
from ui.components import pipeline_builder, sequence_editor

DEFAULT_A = [1, 2, 4, 8, 7, 5]
DEFAULT_B = [3, 9, 6, 6, 9, 3]
DEFAULT_PIPELINE = [
    {"op": "align", "params": {}},
    {"op": "map_product", "params": {}},
    {"op": "agg_sum", "params": {}},
]

# Presets (design_document §12)
PRESETS = {
    "Cross-correlation scan": {
        "A": DEFAULT_A,
        "B": DEFAULT_B,
        "pipeline": [
            {"op": "align", "params": {}},
            {"op": "map_product", "params": {}},
            {"op": "agg_sum", "params": {}},
        ],
    },
    "Mismatch energy": {
        "A": DEFAULT_A,
        "B": DEFAULT_B,
        "pipeline": [
            {"op": "align", "params": {}},
            {"op": "map_diff", "params": {}},
            {"op": "transform_power", "params": {"p": 2}},
            {"op": "agg_sum", "params": {}},
        ],
    },
    "Residue kaleidoscope": {
        "A": DEFAULT_A,
        "B": DEFAULT_B,
        "pipeline": [
            {"op": "align", "params": {}},
            {"op": "map_sum", "params": {}},
            {"op": "transform_mod", "params": {"m": 7}},
        ],
    },
    "Binary mask art": {
        "A": DEFAULT_A,
        "B": DEFAULT_B,
        "pipeline": [
            {"op": "align", "params": {}},
            {"op": "map_diff", "params": {}},
            {"op": "transform_abs", "params": {}},
            {"op": "filter_threshold", "params": {"t": 2, "above": False}},
            {"op": "agg_run_count", "params": {}},
        ],
    },
    # Additional presets (beads pattern_toy-s0i)
    "Max alignment": {
        "A": DEFAULT_A,
        "B": DEFAULT_B,
        "pipeline": [
            {"op": "align", "params": {}},
            {"op": "map_product", "params": {}},
            {"op": "agg_peakiness", "params": {}},
        ],
    },
    "L1 distance": {
        "A": DEFAULT_A,
        "B": DEFAULT_B,
        "pipeline": [
            {"op": "align", "params": {}},
            {"op": "map_diff", "params": {}},
            {"op": "transform_abs", "params": {}},
            {"op": "agg_sum", "params": {}},
        ],
    },
    "Correlation entropy": {
        "A": DEFAULT_A,
        "B": DEFAULT_B,
        "pipeline": [
            {"op": "align", "params": {}},
            {"op": "map_product", "params": {}},
            {"op": "transform_normalize", "params": {"mode": "zscore"}},
            {"op": "agg_entropy", "params": {"bins": 10}},
        ],
    },
    "Smooth then peak": {
        "A": DEFAULT_A,
        "B": DEFAULT_B,
        "pipeline": [
            {"op": "align", "params": {}},
            {"op": "map_product", "params": {}},
            {"op": "transform_smooth", "params": {"window": 2}},
            {"op": "agg_peakiness", "params": {}},
        ],
    },
    "Top-2 agreement": {
        "A": DEFAULT_A,
        "B": DEFAULT_B,
        "pipeline": [
            {"op": "align", "params": {}},
            {"op": "map_diff", "params": {}},
            {"op": "transform_abs", "params": {}},
            {"op": "filter_top_k", "params": {"k": 2}},
        ],
    },
    "Run length similar": {
        "A": DEFAULT_A,
        "B": DEFAULT_B,
        "pipeline": [
            {"op": "align", "params": {}},
            {"op": "map_diff", "params": {}},
            {"op": "transform_abs", "params": {}},
            {"op": "filter_threshold", "params": {"t": 1, "above": False}},
            {"op": "agg_run_count", "params": {}},
        ],
    },
    "Spectral peak": {
        "A": DEFAULT_A,
        "B": DEFAULT_B,
        "pipeline": [
            {"op": "align", "params": {}},
            {"op": "map_product", "params": {}},
            {"op": "transform_fft_mag", "params": {}},
        ],
    },
    "Rank correlation": {
        "A": DEFAULT_A,
        "B": DEFAULT_B,
        "pipeline": [
            {"op": "align", "params": {}},
            {"op": "map_product", "params": {}},
            {"op": "transform_rank", "params": {}},
            {"op": "agg_sum", "params": {}},
        ],
    },
    "Mod 10 kaleidoscope": {
        "A": DEFAULT_A,
        "B": DEFAULT_B,
        "pipeline": [
            {"op": "align", "params": {}},
            {"op": "map_sum", "params": {}},
            {"op": "transform_mod", "params": {"m": 10}},
        ],
    },
    "Bandpass energy": {
        "A": DEFAULT_A,
        "B": DEFAULT_B,
        "pipeline": [
            {"op": "align", "params": {}},
            {"op": "map_product", "params": {}},
            {"op": "filter_bandpass", "params": {"lo": 5, "hi": 50}},
            {"op": "agg_sum", "params": {}},
        ],
    },
}


def init_session_state():
    if "A" not in st.session_state:
        st.session_state.A = DEFAULT_A
    if "B" not in st.session_state:
        st.session_state.B = DEFAULT_B
    if "k" not in st.session_state:
        st.session_state.k = 0
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = DEFAULT_PIPELINE.copy()


def get_valid_sequences():
    """Return (A, B) as arrays if valid same-length; else None and show error."""
    try:
        A, B = as_sequences(st.session_state.A, st.session_state.B)
        return A, B
    except Exception as e:
        st.error(str(e))
        return None, None


def main():
    st.set_page_config(page_title="Pattern Kaleidoscope", layout="wide")
    init_session_state()

    st.sidebar.title("Pattern Kaleidoscope")
    st.sidebar.markdown("Edit sequences and pipeline, then use the tabs.")

    # Sequence editor (text -> list)
    a_str = st.sidebar.text_input("Sequence A (comma-sep)", value=",".join(map(str, st.session_state.A)), key="seq_a")
    b_str = st.sidebar.text_input("Sequence B (comma-sep)", value=",".join(map(str, st.session_state.B)), key="seq_b")
    try:
        from ui.components import parse_sequence_text
        st.session_state.A = parse_sequence_text(a_str)
        st.session_state.B = parse_sequence_text(b_str)
    except ValueError:
        pass

    # Knob slider k
    A, B = get_valid_sequences()
    N = len(st.session_state.A) if st.session_state.A else 6
    k_max = max(0, N - 1)
    st.session_state.k = st.sidebar.slider("Shift k", 0, k_max, st.session_state.k, key="knob_k")

    # Presets
    st.sidebar.subheader("Presets")
    for name, preset in PRESETS.items():
        if st.sidebar.button(name, key=f"preset_{name}"):
            st.session_state.A = list(preset["A"])
            st.session_state.B = list(preset["B"])
            st.session_state.pipeline = [dict(s) for s in preset["pipeline"]]
            st.rerun()

    # Pipeline builder
    st.sidebar.subheader("Pipeline")
    st.session_state.pipeline = pipeline_builder(st.session_state.pipeline, "sidebar_pb")

    if A is None or B is None:
        st.warning("Fix sequence lengths (A and B must have the same length).")
        return

    # Tabs: Alignment, Output Vector, Shift Scan, Heatmap, Graph, Advanced, Export
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
        ["Alignment", "Output Vector", "Shift Scan", "Heatmap", "Graph", "Advanced", "Export"]
    )

    with tab1:
        _render_alignment_tab(A, B)
    with tab2:
        _render_vector_tab(A, B)
    with tab3:
        _render_scan_tab(A, B)
    with tab4:
        _render_heatmap_tab(A, B)
    with tab5:
        _render_graph_tab(A, B)
    with tab6:
        _render_advanced_tab(A, B)
    with tab7:
        _render_export_tab(A, B)


def _render_alignment_tab(A, B):
    frame = create_frame(A, B, st.session_state.k)
    result = run_pipeline(frame, st.session_state.pipeline)
    n = result["N"]
    cols = ["i", "A[i]", "B_shift[i]", "pair", "vector[i]", "mask"]
    rows = []
    for i in range(n):
        rows.append([
            i,
            float(result["A"][i]),
            float(result["B_shift"][i]),
            f"({result['A'][i]:.1f}, {result['B_shift'][i]:.1f})",
            float(result["vector"][i]) if result.get("vector") is not None else "",
            bool(result["mask"][i]) if result.get("mask") is not None else "",
        ])
    st.table([cols] + rows)


def _render_vector_tab(A, B):
    import plotly.express as px
    frame = create_frame(A, B, st.session_state.k)
    result = run_pipeline(frame, st.session_state.pipeline)
    vec = result.get("vector")
    if vec is not None:
        fig = px.bar(x=list(range(len(vec))), y=vec, labels={"x": "index", "y": "value"})
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.write("No vector output.")


def _render_scan_tab(A, B):
    import plotly.express as px
    N = len(A)
    scan = []
    for k in range(N):
        frame = create_frame(A, B, k)
        result = run_pipeline(frame, st.session_state.pipeline)
        scan.append(result.get("scalar") or 0.0)
    fig = px.line(x=list(range(N)), y=scan, labels={"x": "k", "y": "scalar"})
    st.plotly_chart(fig, use_container_width=True)


def _render_heatmap_tab(A, B):
    import plotly.express as px
    N = len(A)
    matrix = []
    for k in range(N):
        frame = create_frame(A, B, k)
        result = run_pipeline(frame, st.session_state.pipeline)
        vec = result.get("vector")
        matrix.append(vec if vec is not None else [0.0] * N)
    fig = px.imshow(matrix, labels=dict(x="index i", y="shift k", color="value"), aspect="auto")
    st.plotly_chart(fig, use_container_width=True)


def _render_graph_tab(A, B):
    import plotly.graph_objects as go
    from core.pipeline import REGISTRY
    frame = create_frame(A, B, st.session_state.k)
    result = run_pipeline(frame, st.session_state.pipeline)
    if result.get("graph") is None and "graph_from_vector" in REGISTRY:
        result = REGISTRY["graph_from_vector"](result, {"edges": "adjacent"})
    g = result.get("graph")
    if not g or not g.get("nodes"):
        st.info("Add **graph_from_vector** to your pipeline to see the graph, or ensure pipeline produces a vector.")
        return
    nodes, edges = g["nodes"], g.get("edges", [])
    node_ids = [n["id"] for n in nodes]
    id_to_idx = {tid: i for i, tid in enumerate(node_ids)}
    try:
        import networkx as nx
        G = nx.Graph()
        G.add_nodes_from(node_ids)
        for e in edges:
            G.add_edge(e["src"], e["dst"], weight=e.get("weight", 1))
        pos = nx.spring_layout(G, seed=42)
    except ImportError:
        import math
        n = len(nodes)
        pos = {node_ids[i]: (math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n)) for i in range(n)}
    xs = [pos[n["id"]][0] for n in nodes]
    ys = [pos[n["id"]][1] for n in nodes]
    edge_x, edge_y = [], []
    for e in edges:
        i0, i1 = id_to_idx.get(e["src"]), id_to_idx.get(e["dst"])
        if i0 is not None and i1 is not None:
            edge_x += [xs[i0], xs[i1], None]
            edge_y += [ys[i0], ys[i1], None]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=edge_x, y=edge_y, line=dict(width=1, color="#888"), hoverinfo="none", mode="lines"))
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="markers+text", text=[n["label"] for n in nodes],
        textposition="top center", marker=dict(size=12, color=[n["value"] for n in nodes], colorscale="Viridis"),
        hovertext=[f"i={n['label']} value={n['value']}" for n in nodes],
    ))
    fig.update_layout(showlegend=False, xaxis=dict(showticklabels=False), yaxis=dict(showticklabels=False))
    st.plotly_chart(fig, use_container_width=True)


def _render_advanced_tab(A, B):
    import numpy as np
    import plotly.express as px
    from core.pipeline import REGISTRY
    frame = create_frame(A, B, st.session_state.k)
    result = run_pipeline(frame, st.session_state.pipeline)
    vec = result.get("vector")
    col1, col2 = st.columns(2)
    with col1:
        if vec is not None:
            m, mx = np.mean(vec), np.max(vec)
            peak = float(mx / m) if m and m != 0 else float("nan")
            st.metric("Peakiness (max/mean)", f"{peak:.3f}")
        mask = result.get("mask")
        if mask is not None and len(mask) > 0:
            mask = np.asarray(mask)
            run_starts = np.zeros(len(mask), dtype=bool)
            run_starts[0] = bool(mask[0])
            run_starts[1:] = mask[1:] & ~mask[:-1]
            st.metric("Run count (mask)", int(np.sum(run_starts)))
    with col2:
        st.caption("Metrics from current pipeline output.")
    st.subheader("FFT magnitude")
    if vec is not None and "transform_fft_mag" in REGISTRY:
        fft_frame = dict(frame)
        fft_frame["vector"] = np.asarray(vec)
        fft_result = REGISTRY["transform_fft_mag"](fft_frame, {})
        mag = fft_result.get("vector")
        if mag is not None:
            fig = px.bar(x=list(range(len(mag))), y=mag, labels={"x": "bin", "y": "magnitude"})
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.write("Add a vector-producing step to the pipeline to see FFT magnitude.")


def _render_export_tab(A, B):
    import json
    from datetime import datetime
    from core.session import save_state
    st.subheader("Export session JSON")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = f"session_{ts}.json"
    payload = {"A": list(A), "B": list(B), "k": st.session_state.k, "pipeline": st.session_state.pipeline, "viz": {}}
    content = json.dumps(payload, indent=2)
    if st.button("Save state"):
        save_state(path, A=list(A), B=list(B), k=st.session_state.k, pipeline=st.session_state.pipeline)
        st.success(f"Saved to {path}")
    st.download_button("Download JSON", content, file_name=path, mime="application/json")


if __name__ == "__main__":
    main()
