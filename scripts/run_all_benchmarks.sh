#!/usr/bin/env bash
# Runs every benchmark binary that was built and collects CSVs in results/.
# On a machine with no CUDA compiler, only the CPU matmul benchmark runs --
# the GPU ones are silently skipped (CMake never builds them in that case).
set -euo pipefail

BUILD_DIR="${1:-build}"
RESULTS_DIR="results"
mkdir -p "$RESULTS_DIR"

echo "== CPU matmul benchmark =="
if [ -x "$BUILD_DIR/bin/bench_cpu" ]; then
    MODEL_ARG=""
    if [ -f "data/model_weights.bin" ]; then
        MODEL_ARG="data/model_weights.bin"
    fi
    "$BUILD_DIR/bin/bench_cpu" $MODEL_ARG > "$RESULTS_DIR/cpu_matmul.csv"
else
    echo "bench_cpu not built -- run cmake --build $BUILD_DIR first"
fi

if [ -x "$BUILD_DIR/bin/bench_matmul" ]; then
    echo "== GPU matmul benchmark (naive/tiled/optimized) =="
    "$BUILD_DIR/bin/bench_matmul" > "$RESULTS_DIR/gpu_matmul.csv"
else
    echo "bench_matmul not built (no CUDA compiler found) - skipping GPU matmul benchmark"
fi

if [ -x "$BUILD_DIR/bin/bench_inference" ] && [ -f "data/model_weights.bin" ]; then
    echo "== GPU inference benchmark (latency/throughput, batching, streams) =="
    (cd "$RESULTS_DIR" && "../$BUILD_DIR/bin/bench_inference" "../data/model_weights.bin")
else
    echo "bench_inference not built, or data/model_weights.bin missing - skipping GPU inference benchmark"
    echo "  (train one with: cd python && python train_reference_model.py)"
fi

echo "Done. CSVs are in $RESULTS_DIR/. Run: python3 benchmarks/plot_results.py"
