// ReLU and bias-add kernels used after each linear layer in the engine.
#include "mge/cuda_kernels.cuh"
#include "mge/cuda_utils.cuh"

namespace mge::cuda {
namespace {

__global__ void relu_kernel(float* __restrict__ x, size_t n) {
    size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (idx < n) x[idx] = fmaxf(x[idx], 0.0f);
}

__global__ void add_bias_rows_kernel(float* __restrict__ x, const float* __restrict__ bias, int rows,
                                      int cols, bool apply_relu) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || col >= cols) return;

    size_t idx = static_cast<size_t>(row) * cols + col;
    float v = x[idx] + bias[col];
    x[idx] = apply_relu ? fmaxf(v, 0.0f) : v;
}

} // namespace

void relu_inplace(float* dX, size_t n, cudaStream_t stream) {
    const int threads = 256;
    const int blocks = static_cast<int>((n + threads - 1) / threads);
    relu_kernel<<<blocks, threads, 0, stream>>>(dX, n);
    CUDA_CHECK(cudaGetLastError());
}

void add_bias_rows(float* dX, const float* dBias, int rows, int cols, bool apply_relu, cudaStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((cols + block.x - 1) / block.x, (rows + block.y - 1) / block.y);
    add_bias_rows_kernel<<<grid, block, 0, stream>>>(dX, dBias, rows, cols, apply_relu);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace mge::cuda
