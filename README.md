# Mini GPU Inference Engine

A small neural-network inference engine built from scratch in C++/CUDA --
matrix multiplication, ReLU, softmax, and parallel reduction kernels, executing
a pretrained MLP without PyTorch doing any of the on-device computation.
PyTorch is used only to train the reference model and to check the engine's
numerics against ground truth.

## Status / honesty note

This was written on a Mac with no NVIDIA GPU, so every piece of it has been
verified a different way:

- **CPU reference** (`mge_cpu`, `bench_cpu`, the three CTest cases): written,
  compiled, and run right on that Mac -- `ctest --test-dir build` passes
  there.
- **Stage 1-3 matmul kernels** (naive, tiled, optimized), in isolation:
  compiled and executed on a real NVIDIA GPU via [Compiler Explorer's public
  API](https://godbolt.org/api/) (NVCC 13.4.2, `sm_75`), matching the CPU
  reference across tile-divisible and non-divisible matrix sizes. See
  [`verification/README.md`](verification/README.md).
- **The full project** -- CMake build, every CUDA kernel, the engine, the
  batched/stream version, Python training, and the correctness check --
  has been built and run end to end on a real GPU, via
  `scripts/kaggle_notebook.ipynb` on Kaggle (2x Tesla T4, driver 580.178.04,
  CUDA 13.0, nvcc 13.0.88). Result: CMake found and built every CUDA target,
  all 3 CTest cases passed, the model trained, and the correctness check
  **PASSED**: `max_abs_error=8.05e-07` against the PyTorch reference (well
  under the `1e-3` tolerance), with softmax rows confirmed summing to 1. The
  executed notebook is saved at
  [`verification/kaggle_full_run_executed.ipynb`](verification/kaggle_full_run_executed.ipynb)
  as a record of the actual run. Real benchmark numbers are below.

So the "trust nothing until it's run on real hardware" rule from stage 4 has
actually been satisfied here -- this isn't just hand-traced CUDA anymore.

## Architecture

```
                 CPU Host
         (receives input, manages execution)
                    |
                    v
        CPU -> GPU memory transfer (H2D)
                    |
                    v
      +---------------------------------+
      |       GPU execution engine      |
      |                                  |
      |  matmul_optimized  (stage 1-3)   |
      |        |                         |
      |  add_bias_rows + ReLU            |
      |        |  (repeated per layer)   |
      |        v                         |
      |  matmul_optimized -> bias        |
      |        |                         |
      |        v                         |
      |  softmax_rows (parallel          |
      |    reduction: max, then sum)     |
      |                                  |
      |  GPU memory management:          |
      |  DeviceBuffer<T> (RAII),         |
      |  pinned host buffers + streams   |
      |  for concurrent batches          |
      +---------------------------------+
                    |
                    v
        GPU -> CPU memory transfer (D2H)
                    |
                    v
         Inference output: predictions,
           latency, throughput
```

## The five stages, mapped to files

| Stage | What | Where |
|---|---|---|
| 1 | CPU matmul + naive CUDA matmul (one thread per output element) | `src/cpu/matmul_cpu.cpp`, `src/cuda/matmul_naive.cu` |
| 2 | Tiled matmul (shared memory, `__syncthreads`) | `src/cuda/matmul_tiled.cu` |
| 3 | Optimized memory access (coalescing, register blocking, occupancy) | `src/cuda/matmul_optimized.cu` |
| 4 | Execute a small pretrained NN; inference + tensor ops | `include/mge/engine.hpp`, `src/cuda/engine.cu`, `python/train_reference_model.py` |
| 5 | Batching + concurrent execution (multiple CUDA streams) | `include/mge/batch_engine.hpp`, `src/cuda/batch_engine.cu` |

ReLU and softmax (with its parallel-reduction max/sum) live in
`src/cuda/elementwise.cu` and `src/cuda/softmax.cu`; a standalone parallel-sum
primitive used for sanity checks is in `src/cuda/reduction.cu`.

The model is a 3-layer MLP (`784 -> 256 -> 128 -> 10`, ReLU hidden
activations, softmax output -- deliberately MNIST-shaped, trained by default
on synthetic data so the whole pipeline is self-contained). The engine's
`forward_layers()` is literally: call `matmul_optimized` (stage 3) for each
layer, add bias (+ReLU on hidden layers), then `softmax_rows` on the last
layer's output -- it's built directly on top of the stage 1-3 primitives, not
a separate implementation.

## Edge cases handled

- **Dimensions not divisible by block/tile size**: every kernel bounds-checks
  loads/stores and zero-pads out-of-range shared-memory tile elements
  (`matmul_naive.cu`, `matmul_tiled.cu`, `matmul_optimized.cu`).
- **Out-of-bounds memory access**: same bounds checks; `DeviceBuffer` never
  hands out a raw pointer without tracking its allocated count.
- **Race conditions / synchronization**: `__syncthreads()` around every shared
  memory tile load/use; `BatchedEngine::infer_many` processes requests in
  rounds so a stream's pinned host buffer is never overwritten while an async
  copy from it is still in flight (see the comment in `batch_engine.cu` --
  this was the trickiest correctness issue in the whole project).
- **Running out of GPU memory**: `DeviceBuffer::allocate` checks `cudaMalloc`'s
  return value and throws a descriptive `std::runtime_error` instead of
  silently continuing with a null pointer.
- **CPU-GPU transfer overhead**: `Engine::infer` reports H2D / compute / D2H
  as separate timings so transfer cost is visible, not hidden inside a single
  "total" number; stage 5 uses pinned memory + streams specifically to
  overlap transfer with compute.
- **Floating-point precision**: `python/compare_correctness.py` checks against
  an explicit absolute tolerance (not bit-exact equality) and also checks that
  softmax rows still sum to ~1.

## Building

Requires CMake >= 3.18 and a C++17 compiler. CUDA (nvcc, CUDA >= 11) is
optional -- if it's not found, CMake builds only the CPU-only targets
(`mge_cpu`, `bench_cpu`, and the two CTest cases) and prints a warning instead
of failing.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

On a CUDA machine this additionally builds `bench_matmul`, `run_inference`,
and `bench_inference` in `build/bin/`.

### Remote GPU setup (if you're on a Mac/no local NVIDIA GPU)

Pick based on what you're trying to do:

- **Just sanity-check a single kernel** (no CMake, no Python): use
  [Compiler Explorer](https://cuda.godbolt.org/), free, no signup, and it
  really does execute on NVIDIA hardware (not just compile to PTX/SASS) --
  NVIDIA added that in 2022. Paste a self-contained kernel + `main()` into the
  editor and turn on "Execute the code", or hit its public REST API with
  `curl`/Python the way `verification/README.md` does. Good for one file at a
  time; it won't build this project's CMake/multi-file setup or run the
  Python training step.
- **Run the whole project** (build + correctness check + benchmarks, exactly
  what `scripts/run_all_benchmarks.sh` does): use
  **[`scripts/modal_run.py`](scripts/modal_run.py)**, which spins up a CUDA
  container on [Modal](https://modal.com) (serverless GPU, $30/month free
  compute credit on the Starter plan, no card required to start), builds the
  project, trains the model, runs the correctness check, runs every
  benchmark, and zips the results back to your machine. One-time setup:
  ```bash
  pip install modal
  modal setup        # opens a browser to link your free account
  modal run scripts/modal_run.py
  ```
- **Kaggle Notebooks**: a full Linux shell with a real GPU (T4/P100, ~30
  free GPU-hours/week), good if you want to poke around interactively rather
  than run a script end-to-end. Create a notebook, enable a GPU accelerator,
  `!git clone` this repo, then run the build steps above via `!` cells.
- **A cloud GPU instance you rent directly**: AWS (`g4dn`/`g5`), GCP, Lambda
  Labs, Paperspace, or RunPod -- any Ubuntu image with the CUDA toolkit
  installed (or install it yourself: see NVIDIA's [Linux installation
  guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)). Not
  free, but gives you SSH and full control.
- **University HPC cluster**, if your school has one with GPU nodes.
- **Google Colab**: free T4, ~12h session cap, no SSH -- workable via `!`
  cells but clunkier than Kaggle for a full CMake build.

Once there (other than Modal, which handles this for you): `git clone` this
repo, `nvidia-smi` to confirm the GPU is visible, then follow the build steps
above. `nvcc --version` should show CUDA >= 11.

## Training the reference model and checking correctness

```bash
cd python
pip install -r requirements.txt
python train_reference_model.py            # writes ../data/model_weights.bin
python generate_test_vectors.py            # writes ../data/test_vectors_{input.bin,expected.npy}
cd ..

./build/bin/run_inference data/model_weights.bin 32 \
    data/test_vectors_actual.bin data/test_vectors_input.bin

python python/compare_correctness.py \
    --expected data/test_vectors_expected.npy \
    --actual data/test_vectors_actual.bin
```

`compare_correctness.py` exits non-zero on failure -- treat that as a hard
gate before looking at any benchmark numbers.

## Benchmarking

```bash
./scripts/run_all_benchmarks.sh build
python3 benchmarks/plot_results.py
```

This produces, in `results/`:
- `cpu_matmul.csv` / `gpu_matmul.csv` -- GFLOPS per kernel per matrix size,
  each GPU row including `max_abs_err_vs_cpu` (correctness, not just speed).
- `latency_vs_batch.csv` -- single-stream inference latency & throughput
  across batch sizes 1..1024.
- `stream_scaling.csv` -- throughput for 64 independent 8-sample requests,
  swept over 1/2/4/8 concurrent CUDA streams.
- `matmul_gflops.png`, `cpu_vs_gpu_speedup.png`, `latency_vs_batch.png`,
  `stream_scaling.png` -- charts built from the above.

### Results

From the Kaggle run (2x Tesla T4, CUDA 13.0) --
[full notebook output](verification/kaggle_full_run_executed.ipynb), raw
CSVs in [`results/`](results/) and charts in
[`results/matmul_gflops.png`](results/matmul_gflops.png) /
[`results/cpu_vs_gpu_speedup.png`](results/cpu_vs_gpu_speedup.png) /
[`results/latency_vs_batch.png`](results/latency_vs_batch.png) /
[`results/stream_scaling.png`](results/stream_scaling.png).

| Matrix size | CPU (ms) | Naive GPU (ms) | Tiled GPU (ms) | Optimized GPU (ms) | CPU/opt speedup |
|---|---|---|---|---|---|
| 256 | 20.9 | 0.127 | 0.109 | 0.141 | 148x |
| 512 | 226.2 | 0.997 | 0.799 | 0.600 | 377x |
| 1024 | 3234.0 | 9.183 | 5.148 | 3.252 | 994x |
| 1536 | -- (not CPU-benchmarked) | 24.80 | 10.32 | 7.095 | -- |
| 2048 | -- (not CPU-benchmarked) | 47.63 | 25.27 | 16.25 | -- |

`bench_cpu`'s fixed size list stops at 1024 since CPU matmul at 2048 would
take tens of seconds; the GPU-only rows are still real, measured numbers.

Interesting wrinkle in the data: at every size, naive/tiled/optimized all
report the *exact same* `max_abs_err_vs_cpu` (e.g. `5.72e-06` at N=256,
`3.43e-05` at N=2048) -- i.e. all three kernels agree with each other and the
CPU reference bit-for-bit, with error growing only from float32
accumulation over more terms as N grows, not from a correctness bug in any
one kernel. Same pattern as the Compiler Explorer check in
[`verification/`](verification/README.md), now confirmed on the actual
engine's build. The optimized kernel also isn't reliably faster than tiled at
every size (512: tiled 336 GFLOPS vs. optimized 447 GFLOPS, so optimized
wins there; but at 256 tiled edges it out, 308 vs. 238 GFLOPS) -- register
blocking has more overhead to amortize at small N, which is a real,
measured effect, not a fluke.

CPU full forward pass (batch=32, trained weights): **11.734 ms**.

Single-stream inference latency/throughput, batch size 1..1024 (`Engine::infer`):

| Batch size | Latency (ms) | Throughput (samples/sec) |
|---|---|---|
| 1 | 0.344 | 2,905 |
| 4 | 0.347 | 11,521 |
| 16 | 0.359 | 44,570 |
| 64 | 0.403 | 158,699 |
| 256 | 0.688 | 371,942 |
| 1024 | 1.489 | 687,831 |

Throughput scaling with concurrent CUDA streams (64 independent 8-sample
requests, `BatchedEngine::infer_many`) -- confirms stage 5's whole point,
overlapping independent requests across streams gives a real ~5x throughput
gain going from 1 to 8 streams:

| Concurrent streams | Wall time (ms) | Throughput (samples/sec) |
|---|---|---|
| 1 | 19.99 | 25,618 |
| 2 | 10.79 | 47,459 |
| 4 | 6.21 | 82,458 |
| 8 | 3.98 | 128,538 |

## Technology stack

C++17 (core engine) - CUDA (GPU kernels) - Python/PyTorch (reference model,
training, correctness testing) - NVIDIA Nsight (recommended for profiling
memory bandwidth/occupancy once you're on real hardware) - CMake (build
system).

## Project layout

```
include/mge/       public headers (tensor, CPU ops, model I/O, CUDA utils/kernels, engine)
src/cpu/           CPU reference implementation (matmul, activations, model loader)
src/cuda/          CUDA kernels + engine + batched/stream engine
src/apps/          CLI binaries: bench_cpu, bench_matmul, run_inference, bench_inference
tests/cpu/         CTest correctness tests for the CPU reference path
python/            model definition, training/export, test-vector generation, correctness check
benchmarks/        plot_results.py
scripts/           run_all_benchmarks.sh
data/, results/    generated artifacts (gitignored except for .gitkeep)
```
