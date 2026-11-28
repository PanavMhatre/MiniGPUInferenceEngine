// Row-wise softmax over a [rows, cols] matrix, in place. One block per row.
// Uses the "parallel reduction" primitive from the architecture diagram twice
// per row: once to find the row max (for numerical stability), once to find
// the row sum. Reduction is warp-shuffle based with one shared-memory slot per
// warp for the cross-warp combine step.
#include <cfloat>

#include "mge/cuda_kernels.cuh"
#include "mge/cuda_utils.cuh"

namespace mge::cuda {
namespace {

__inline__ __device__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

__inline__ __device__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void softmax_rows_kernel(float* __restrict__ x, int rows, int cols) {
    extern __shared__ float sdata[]; // one slot per warp

    int row = blockIdx.x;
    if (row >= rows) return;
    float* row_ptr = x + static_cast<size_t>(row) * cols;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int num_warps = (blockDim.x + 31) / 32;

    // 1) row max
    float local_max = -FLT_MAX;
    for (int c = tid; c < cols; c += blockDim.x) {
        local_max = fmaxf(local_max, row_ptr[c]);
    }
    local_max = warp_reduce_max(local_max);
    if (lane == 0) sdata[warp_id] = local_max;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < num_warps) ? sdata[lane] : -FLT_MAX;
        v = warp_reduce_max(v);
        if (lane == 0) sdata[0] = v;
    }
    __syncthreads();
    float row_max = sdata[0];
    __syncthreads();

    // 2) exponentiate (in place) and accumulate the row sum
    float local_sum = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        float e = __expf(row_ptr[c] - row_max);
        row_ptr[c] = e;
        local_sum += e;
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) sdata[warp_id] = local_sum;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < num_warps) ? sdata[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) sdata[0] = v;
    }
    __syncthreads();
    float row_sum = sdata[0];
    __syncthreads();

    // 3) normalize
    float inv_sum = 1.0f / row_sum;
    for (int c = tid; c < cols; c += blockDim.x) {
        row_ptr[c] *= inv_sum;
    }
}

} // namespace

void softmax_rows(float* dX, int rows, int cols, cudaStream_t stream) {
    int threads = 128;
    if (cols < threads) {
        threads = ((cols + 31) / 32) * 32; // round up to a whole number of warps
        if (threads < 32) threads = 32;
    }
    int num_warps = (threads + 31) / 32;
    size_t shmem = num_warps * sizeof(float);

    softmax_rows_kernel<<<rows, threads, shmem, stream>>>(dX, rows, cols);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace mge::cuda
