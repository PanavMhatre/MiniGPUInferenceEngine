// Standalone two-pass parallel reduction (grid-stride load + warp-shuffle
// tree reduction), exposed as reduce_sum(). Used by bench apps as an
// independent sanity check (e.g. summing a batch of softmax rows should give
// back `batch`, since each row sums to 1).
//
// NOTE: not thread-safe / not reentrant across concurrent host threads -- it
// caches one scratch device buffer in a thread_local static. Fine for the
// single-threaded benchmark/demo binaries in this project; a production
// version would take the scratch buffer as a parameter instead.
#include "mge/cuda_kernels.cuh"
#include "mge/cuda_utils.cuh"

namespace mge::cuda {
namespace {

__inline__ __device__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void reduce_sum_kernel(const float* __restrict__ in, float* __restrict__ partial, size_t n) {
    extern __shared__ float sdata[];
    size_t tid = threadIdx.x;
    size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) * 2 + threadIdx.x;
    size_t grid_stride = static_cast<size_t>(blockDim.x) * 2 * gridDim.x;

    float sum = 0.0f;
    while (idx < n) {
        sum += in[idx];
        if (idx + blockDim.x < n) sum += in[idx + blockDim.x];
        idx += grid_stride;
    }

    int lane = tid & 31;
    int warp_id = tid >> 5;
    sum = warp_reduce_sum(sum);
    if (lane == 0) sdata[warp_id] = sum;
    __syncthreads();

    int num_warps = (blockDim.x + 31) / 32;
    if (warp_id == 0) {
        float v = (lane < num_warps) ? sdata[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) partial[blockIdx.x] = v;
    }
}

__global__ void reduce_final_kernel(const float* __restrict__ partial, float* __restrict__ result, int n) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) sum += partial[i];

    int lane = tid & 31;
    int warp_id = tid >> 5;
    sum = warp_reduce_sum(sum);
    if (lane == 0) sdata[warp_id] = sum;
    __syncthreads();

    int num_warps = (blockDim.x + 31) / 32;
    if (warp_id == 0) {
        float v = (lane < num_warps) ? sdata[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) *result = v;
    }
}

} // namespace

void reduce_sum(const float* dIn, float* dResult, size_t n, cudaStream_t stream) {
    const int threads = 256;
    int blocks = static_cast<int>((n + threads * 2 - 1) / (threads * 2));
    blocks = blocks < 1 ? 1 : blocks;
    blocks = blocks > 1024 ? 1024 : blocks;

    static thread_local float* d_partial = nullptr;
    static thread_local int d_partial_cap = 0;
    if (blocks > d_partial_cap) {
        if (d_partial) cudaFree(d_partial);
        CUDA_CHECK(cudaMalloc(&d_partial, blocks * sizeof(float)));
        d_partial_cap = blocks;
    }

    size_t shmem = ((threads + 31) / 32) * sizeof(float);
    reduce_sum_kernel<<<blocks, threads, shmem, stream>>>(dIn, d_partial, n);
    CUDA_CHECK(cudaGetLastError());

    const int final_threads = 256;
    size_t final_shmem = ((final_threads + 31) / 32) * sizeof(float);
    reduce_final_kernel<<<1, final_threads, final_shmem, stream>>>(d_partial, dResult, blocks);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace mge::cuda
