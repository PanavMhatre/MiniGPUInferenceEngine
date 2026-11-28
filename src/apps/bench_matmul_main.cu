// Benchmarks naive / tiled / optimized CUDA matmul kernels across a range of
// sizes, checking each GPU result against the CPU reference (max abs error)
// so a benchmark number is never reported without a correctness check next
// to it. Prints CSV to stdout: redirect to results/gpu_matmul.csv and feed it
// to benchmarks/plot_results.py.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

#include "mge/cpu_ops.hpp"
#include "mge/cuda_kernels.cuh"
#include "mge/cuda_utils.cuh"
#include "mge/tensor.hpp"

using namespace mge;

namespace {

void fill_random(Tensor2D& t, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < t.size(); ++i) t.data()[i] = dist(rng);
}

float max_abs_diff(const Tensor2D& a, const Tensor2D& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a.data()[i] - b.data()[i]));
    return m;
}

using KernelFn = void (*)(const float*, const float*, float*, int, int, int, cudaStream_t);

double run_gpu(KernelFn kernel, const Tensor2D& A, const Tensor2D& B, Tensor2D& C_out, int trials) {
    const int M = A.rows(), K = A.cols(), N = B.cols();
    cuda::DeviceBuffer<float> dA(A.size()), dB(B.size()), dC(static_cast<size_t>(M) * N);
    dA.copy_from_host(A.data(), A.size());
    dB.copy_from_host(B.data(), B.size());
    CUDA_CHECK(cudaDeviceSynchronize());

    kernel(dA.data(), dB.data(), dC.data(), M, K, N, 0); // warmup
    CUDA_CHECK(cudaDeviceSynchronize());

    cuda::CudaEventTimer timer;
    timer.start();
    for (int t = 0; t < trials; ++t) {
        kernel(dA.data(), dB.data(), dC.data(), M, K, N, 0);
    }
    float ms = timer.stop_ms();

    C_out.resize(M, N);
    dC.copy_to_host(C_out.data(), C_out.size());
    CUDA_CHECK(cudaDeviceSynchronize());

    return ms / trials;
}

} // namespace

int main() {
    std::mt19937 rng(7);
    const std::vector<int> sizes = {256, 512, 1024, 1536, 2048};
    const int trials = 10;

    struct KernelEntry {
        const char* name;
        KernelFn fn;
    };
    const KernelEntry kernels[] = {
        {"naive", cuda::matmul_naive},
        {"tiled", cuda::matmul_tiled},
        {"optimized", cuda::matmul_optimized},
    };

    std::cout << "size,kernel,ms,gflops,max_abs_err_vs_cpu\n";

    for (int n : sizes) {
        Tensor2D A(n, n), B(n, n), C_ref;
        fill_random(A, rng);
        fill_random(B, rng);
        cpu::matmul(A, B, C_ref);

        const double flops = 2.0 * n * n * n;

        for (const auto& k : kernels) {
            Tensor2D C_gpu;
            double ms = run_gpu(k.fn, A, B, C_gpu, trials);
            float err = max_abs_diff(C_ref, C_gpu);
            double gflops = flops / (ms / 1000.0) / 1e9;
            std::cout << n << "," << k.name << "," << ms << "," << gflops << "," << err << "\n";
        }
    }
    return 0;
}
