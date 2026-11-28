// Stage 3: tiled matmul + 1D register blocking + coalesced cooperative loads.
//
// Each block computes a BM x BN tile of C. Instead of one thread per output
// element (stage 2), each thread owns TM output elements in a single column,
// so blockDim = (BN, BM/TM). That raises arithmetic intensity: every value
// pulled from shared memory into registers is reused TM times before the next
// load, cutting shared-memory traffic relative to stage 2.
//
// Tile loads are cooperative and index-linearized across all threads in the
// block (`linear_tid`), with the fastest-varying index matching the
// fastest-varying global memory index -- so consecutive threads touch
// consecutive addresses (coalesced), and out-of-range elements are
// zero-padded exactly like stage 2 to handle M/K/N not divisible by the tile
// size. The inner-loop reads (As[r][kk] broadcast across a warp's fixed ty,
// Bs[kk][tx] contiguous across a warp's tx) are naturally bank-conflict-free
// for this access pattern, so no extra shared-memory padding is needed.
#include "mge/cuda_kernels.cuh"
#include "mge/cuda_utils.cuh"

namespace mge::cuda {
namespace {

constexpr int BM = 64; // output tile rows per block
constexpr int BN = 64; // output tile cols per block
constexpr int BK = 16; // K-dimension chunk per iteration
constexpr int TM = 4;  // output rows computed per thread

__global__ void matmul_optimized_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                         float* __restrict__ C, int M, int K, int N) {
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    const int tx = threadIdx.x; // 0..BN-1: output column within the tile
    const int ty = threadIdx.y; // 0..(BM/TM)-1: output row-group within the tile
    const int linear_tid = ty * BN + tx;
    const int num_threads = BN * (BM / TM);

    const int block_row0 = blockIdx.y * BM;
    const int block_col0 = blockIdx.x * BN;

    float acc[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) acc[i] = 0.0f;

    const int num_k_tiles = (K + BK - 1) / BK;
    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int k0 = kt * BK;

        for (int idx = linear_tid; idx < BM * BK; idx += num_threads) {
            int r = idx / BK;
            int c = idx % BK;
            int g_row = block_row0 + r;
            int g_col = k0 + c;
            As[r][c] = (g_row < M && g_col < K) ? A[g_row * K + g_col] : 0.0f;
        }
        for (int idx = linear_tid; idx < BK * BN; idx += num_threads) {
            int r = idx / BN;
            int c = idx % BN;
            int g_row = k0 + r;
            int g_col = block_col0 + c;
            Bs[r][c] = (g_row < K && g_col < N) ? B[g_row * N + g_col] : 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float b_val = Bs[kk][tx];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                int r = ty * TM + i;
                acc[i] += As[r][kk] * b_val;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        int g_row = block_row0 + ty * TM + i;
        int g_col = block_col0 + tx;
        if (g_row < M && g_col < N) {
            C[g_row * N + g_col] = acc[i];
        }
    }
}

} // namespace

void matmul_optimized(const float* dA, const float* dB, float* dC, int M, int K, int N, cudaStream_t stream) {
    dim3 block(BN, BM / TM);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    matmul_optimized_kernel<<<grid, block, 0, stream>>>(dA, dB, dC, M, K, N);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace mge::cuda
