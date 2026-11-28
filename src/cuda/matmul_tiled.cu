// Stage 2: shared-memory tiled matmul. Each block cooperatively loads a
// TILExTILE tile of A and B into shared memory and reuses it for TILE
// multiply-adds per element, cutting global memory traffic by ~TILE x versus
// the naive kernel. Out-of-range tile loads are zero-padded so M/K/N that
// aren't multiples of TILE still produce correct results.
#include "mge/cuda_kernels.cuh"
#include "mge/cuda_utils.cuh"

namespace mge::cuda {
namespace {

constexpr int TILE = 32;

__global__ void matmul_tiled_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                     float* __restrict__ C, int M, int K, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;

    float acc = 0.0f;
    int num_tiles = (K + TILE - 1) / TILE;

    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * TILE + tx;
        int b_row = t * TILE + ty;

        As[ty][tx] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();

#pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}

} // namespace

void matmul_tiled(const float* dA, const float* dB, float* dC, int M, int K, int N, cudaStream_t stream) {
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    matmul_tiled_kernel<<<grid, block, 0, stream>>>(dA, dB, dC, M, K, N);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace mge::cuda
