"""Tests for core.cli (run-one, scan)."""
import json
import subprocess
import sys

from core.alignment import create_frame
from core.pipeline import run_pipeline
from core.sequences import as_sequences

DEFAULT_PIPELINE = [
    {"op": "align", "params": {}},
    {"op": "map_product", "params": {}},
    {"op": "agg_sum", "params": {}},
]


def test_run_one_default_k0():
    A, B = as_sequences([1, 2, 4, 8, 7, 5], [3, 9, 6, 6, 9, 3])
    frame = create_frame(A, B, 0)
    result = run_pipeline(frame, DEFAULT_PIPELINE)
    assert result["scalar"] == 171.0


def test_scan_default_six_values():
    A, B = as_sequences([1, 2, 4, 8, 7, 5], [3, 9, 6, 6, 9, 3])
    N = len(A)
    scan = []
    for k in range(N):
        frame = create_frame(A, B, k)
        result = run_pipeline(frame, DEFAULT_PIPELINE)
        scan.append(result["scalar"])
    assert len(scan) == 6
    assert scan[0] == 171.0
    assert scan[5] == 180.0


def test_cli_run_one_exits_zero():
    r = subprocess.run(
        [sys.executable, "-m", "core.cli", "run-one", "--k", "0"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0
    assert "171" in r.stdout


def test_cli_scan_exits_zero():
    r = subprocess.run(
        [sys.executable, "-m", "core.cli", "scan", "--json"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0
    scan = json.loads(r.stdout)
    assert len(scan) == 6
    assert scan[0] == 171.0
