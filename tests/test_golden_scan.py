"""Golden tests: default sequences + known pipeline scan (design_document §10).

For default A, B and pipeline (align -> map_product -> agg_sum), the scan vector
is fixed. This test stores the expected values and asserts determinism.
"""
import numpy as np

from core.alignment import create_frame
from core.pipeline import run_pipeline
from core.sequences import as_sequences

# Default preset from design_document §2
DEFAULT_A = [1, 2, 4, 8, 7, 5]
DEFAULT_B = [3, 9, 6, 6, 9, 3]
DEFAULT_PIPELINE = [
    {"op": "align", "params": {}},
    {"op": "map_product", "params": {}},
    {"op": "agg_sum", "params": {}},
]

# Golden scan: scalar per k for default A, B and product+sum pipeline (design §10)
GOLDEN_SCAN = np.array([171.0, 153.0, 144.0, 153.0, 171.0, 180.0])


def test_golden_scan_matches_expected():
    """Verify scan under default sequences and product+sum pipeline matches stored golden vector."""
    A, B = as_sequences(DEFAULT_A, DEFAULT_B)
    N = len(A)
    scan = []
    for k in range(N):
        frame = create_frame(A, B, k)
        result = run_pipeline(frame, DEFAULT_PIPELINE)
        scan.append(result["scalar"])
    computed = np.array(scan)
    np.testing.assert_array_almost_equal(computed, GOLDEN_SCAN, err_msg="Scan must match golden reference")


def test_golden_scan_deterministic():
    """Run scan twice; results must be identical."""
    A, B = as_sequences(DEFAULT_A, DEFAULT_B)
    N = len(A)

    def run_scan():
        out = []
        for k in range(N):
            frame = create_frame(A, B, k)
            result = run_pipeline(frame, DEFAULT_PIPELINE)
            out.append(result["scalar"])
        return np.array(out)

    np.testing.assert_array_almost_equal(run_scan(), run_scan(), err_msg="Scan must be deterministic")
