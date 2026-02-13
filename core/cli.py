"""CLI: run pipeline for one k, run scan for all k (design_document Milestone 1)."""

from __future__ import annotations

import argparse
import json
import sys

# Ensure ops are registered when CLI runs
import core.pipeline  # noqa: F401

from core.alignment import create_frame
from core.pipeline import run_pipeline
from core.sequences import as_sequences

DEFAULT_A = [1, 2, 4, 8, 7, 5]
DEFAULT_B = [3, 9, 6, 6, 9, 3]
DEFAULT_PIPELINE = [
    {"op": "align", "params": {}},
    {"op": "map_product", "params": {}},
    {"op": "agg_sum", "params": {}},
]


def parse_seq(s: str) -> list[float]:
    """Parse comma-separated numbers into list of floats."""
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def cmd_run_one(args: argparse.Namespace) -> int:
    """Run pipeline for a single shift k; print scalar (and optionally vector)."""
    A, B = as_sequences(
        parse_seq(args.a) if args.a else DEFAULT_A,
        parse_seq(args.b) if args.b else DEFAULT_B,
    )
    N = len(A)
    k = int(args.k)
    if k < 0 or k >= N:
        print(f"k must be in [0, N-1] = [0, {N-1}]", file=sys.stderr)
        return 1
    pipeline = DEFAULT_PIPELINE if args.pipeline is None else json.loads(args.pipeline)
    frame = create_frame(A, B, k)
    result = run_pipeline(frame, pipeline)
    scalar = result.get("scalar")
    if scalar is not None:
        print(scalar)
    else:
        vec = result.get("vector")
        if vec is not None:
            print(" ".join(str(x) for x in vec))
    return 0


def cmd_scan(args: argparse.Namespace) -> int:
    """Run pipeline for each k in 0..N-1; print one scalar per line (or JSON list)."""
    A, B = as_sequences(
        parse_seq(args.a) if args.a else DEFAULT_A,
        parse_seq(args.b) if args.b else DEFAULT_B,
    )
    N = len(A)
    pipeline = DEFAULT_PIPELINE if args.pipeline is None else json.loads(args.pipeline)
    scan = []
    for k in range(N):
        frame = create_frame(A, B, k)
        result = run_pipeline(frame, pipeline)
        s = result.get("scalar")
        scan.append(s if s is not None else float("nan"))
    if args.json:
        print(json.dumps(scan))
    else:
        for v in scan:
            print(v)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Pattern Kaleidoscope CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    one = sub.add_parser("run-one", help="Run pipeline for one shift k")
    one.add_argument("--a", type=str, help=f"Comma-sep sequence A (default: {DEFAULT_A})")
    one.add_argument("--b", type=str, help=f"Comma-sep sequence B (default: {DEFAULT_B})")
    one.add_argument("--k", type=int, default=0, help="Shift k (default: 0)")
    one.add_argument("--pipeline", type=str, help="JSON array of pipeline steps (default: align, map_product, agg_sum)")
    one.set_defaults(func=cmd_run_one)

    scan = sub.add_parser("scan", help="Run pipeline for all k; output scalar per k")
    scan.add_argument("--a", type=str, help=f"Comma-sep sequence A (default: {DEFAULT_A})")
    scan.add_argument("--b", type=str, help=f"Comma-sep sequence B (default: {DEFAULT_B})")
    scan.add_argument("--pipeline", type=str, help="JSON array of pipeline steps (default: align, map_product, agg_sum)")
    scan.add_argument("--json", action="store_true", help="Output scan as JSON array")
    scan.set_defaults(func=cmd_scan)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
