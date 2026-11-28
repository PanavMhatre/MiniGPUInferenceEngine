"""Compares the C++/CUDA engine's output against the PyTorch reference output
from generate_test_vectors.py. Exit code is 0 on PASS, 1 on FAIL, so it can be
used as a CI/pre-benchmark gate: never trust a benchmark number until this
passes.

Usage:
    python compare_correctness.py --expected ../data/test_vectors_expected.npy \\
        --actual ../data/test_vectors_actual.bin
"""
import argparse

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected", type=str, required=True, help=".npy file from generate_test_vectors.py")
    parser.add_argument("--actual", type=str, required=True,
                         help=".npy, or a raw float32 .bin file shaped [batch, output_dim], from run_inference")
    parser.add_argument("--output-dim", type=int, default=10)
    parser.add_argument("--atol", type=float, default=1e-3)
    args = parser.parse_args()

    expected = np.load(args.expected)

    if args.actual.endswith(".npy"):
        actual = np.load(args.actual)
    else:
        actual = np.fromfile(args.actual, dtype=np.float32).reshape(-1, args.output_dim)

    if actual.shape != expected.shape:
        raise SystemExit(f"shape mismatch: engine={actual.shape} expected={expected.shape}")

    abs_err = np.abs(actual - expected)
    max_err = abs_err.max()
    mean_err = abs_err.mean()
    row_sums = actual.sum(axis=1)
    rows_sum_to_one = np.allclose(row_sums, 1.0, atol=1e-4)
    ok = np.allclose(actual, expected, atol=args.atol) and rows_sum_to_one

    print(f"max_abs_error={max_err:.6e} mean_abs_error={mean_err:.6e} atol={args.atol} "
          f"rows_sum_to_one={rows_sum_to_one} -> {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
