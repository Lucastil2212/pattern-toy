"""CLI export to mp4/gif (design_document §7).

Usage:
  python -m render.export --session <path> --out <mp4>
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

# Project root for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import core.pipeline  # noqa: E402  # register ops
from core.alignment import create_frame
from core.pipeline import run_pipeline
from core.sequences import as_sequences
from core.session import load_state
from render.manim_scene import build_sweep_scene_source


def compute_sweep_data(session_path: str | Path) -> dict:
    """Load session and run pipeline for each k; return data dict for Manim."""
    state = load_state(session_path)
    A, B = as_sequences(state["A"], state["B"])
    N = len(A)
    pipeline = state.get("pipeline") or [
        {"op": "align", "params": {}},
        {"op": "map_product", "params": {}},
        {"op": "agg_sum", "params": {}},
    ]
    scan = []
    heatmap = []
    vectors_per_k = []
    for k in range(N):
        frame = create_frame(A, B, k)
        result = run_pipeline(frame, pipeline)
        scan.append(float(result.get("scalar") or 0.0))
        vec = result.get("vector")
        if vec is not None:
            vectors_per_k.append([float(x) for x in vec])
            heatmap.append([float(x) for x in vec])
        else:
            vectors_per_k.append([0.0] * N)
            heatmap.append([0.0] * N)
    return {
        "N": N,
        "A": list(float(x) for x in A),
        "B": list(float(x) for x in B),
        "scan": scan,
        "heatmap": heatmap,
        "vectors_per_k": vectors_per_k,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Manim sweep from session JSON")
    parser.add_argument("--session", "-s", required=True, help="Path to session JSON")
    parser.add_argument("--out", "-o", default="sweep_output", help="Output path (mp4 or gif)")
    parser.add_argument("--quality", "-q", choices=["l", "m", "h", "p"], default="l", help="Manim quality (l=480p, m=720p, h=1080p, p=1440p)")
    parser.add_argument("--format", "-f", choices=["mp4", "gif"], default="mp4", help="Output format")
    args = parser.parse_args()

    session_path = Path(args.session)
    if not session_path.exists():
        print(f"Session file not found: {session_path}", file=sys.stderr)
        return 1

    data = compute_sweep_data(session_path)
    source = build_sweep_scene_source(data)

    out_path = Path(args.out)
    if out_path.suffix not in (".mp4", ".gif"):
        out_path = out_path.with_suffix(f".{args.format}")

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(source)
        script_path = f.name

    try:
        cmd = [
            sys.executable, "-m", "manim",
            "-p",
            f"-q{args.quality}",
            script_path,
            "SweepScene",
            "-o", out_path.stem,
        ]
        result = subprocess.run(cmd, cwd=Path(script_path).parent)
        if result.returncode != 0:
            print("Manim render failed. Is 'manim' installed? pip install manim", file=sys.stderr)
            return result.returncode
        # Manim writes to media/videos/script_name/quality/SweepScene.mp4
        # We could move it to args.out; for now we rely on -o out_name and manim's output dir
        return 0
    finally:
        Path(script_path).unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
