// Stage 1: naive CUDA matmul. One thread computes one output element, reading
// directly from global memory with no reuse across threads. This is the
// baseline every later stage is measured against.
#include "mge/cuda_kernels.cuh"
#include "mge/cuda_utils.cuh"

namespace mge::cuda {
namespace {

__global__ void matmul_naive_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                     float* __restrict__ C, int M, int K, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return; // guards against M/N not divisible by block size

    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = acc;
}

} // namespace

void matmul_naive(const float* dA, const float* dB, float* dC, int M, int K, int N, cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    matmul_naive_kernel<<<grid, block, 0, stream>>>(dA, dB, dC, M, K, N);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace mge::cuda
