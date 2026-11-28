#pragma once
#include <cstddef>

#include <cuda_runtime.h>

// Kernel launch wrappers. Each of matmul_naive / matmul_tiled / matmul_optimized
// computes C[M,N] = A[M,K] * B[K,N] and corresponds to stage 1 / 2 / 3 of the
// project. All three share the same signature so benchmarks can swap them via
// a function pointer.
namespace mge::cuda {

// Stage 1: one thread per output element, global-memory reads only.
void matmul_naive(const float* dA, const float* dB, float* dC, int M, int K, int N,
                   cudaStream_t stream = 0);

// Stage 2: classic shared-memory tiling (32x32 tiles), still one output element
// per thread.
void matmul_tiled(const float* dA, const float* dB, float* dC, int M, int K, int N,
                   cudaStream_t stream = 0);

// Stage 3: shared-memory tiling + 1D register blocking (each thread accumulates
// several output rows) + coalesced cooperative tile loads, to raise arithmetic
// intensity and bandwidth utilization over the stage-2 kernel.
void matmul_optimized(const float* dA, const float* dB, float* dC, int M, int K, int N,
                       cudaStream_t stream = 0);

// Elementwise ReLU, in place.
void relu_inplace(float* dX, size_t n, cudaStream_t stream = 0);

// X[row][col] += bias[col] for a [rows, cols] row-major matrix, optionally
// followed by ReLU. Used to apply a linear layer's bias after matmul.
void add_bias_rows(float* dX, const float* dBias, int rows, int cols, bool apply_relu,
                    cudaStream_t stream = 0);

// Numerically-stable row-wise softmax over a [rows, cols] matrix, in place.
// Each block handles one row and uses a block-level parallel reduction (warp
// shuffles + shared memory) to find the row max and row sum.
void softmax_rows(float* dX, int rows, int cols, cudaStream_t stream = 0);

// Generic two-pass parallel reduction: *dResult = sum(dIn[0..n)). Not
// thread-safe for concurrent calls from multiple host threads (see reduction.cu).
void reduce_sum(const float* dIn, float* dResult, size_t n, cudaStream_t stream = 0);

} // namespace mge::cuda
