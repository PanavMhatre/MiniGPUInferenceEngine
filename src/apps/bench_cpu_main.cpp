// CPU-only benchmark: pure matmul GFLOPS across sizes, plus (if a trained
// model file is passed) a full MLP forward pass, for comparison against the
// GPU numbers from bench_matmul / bench_inference. Builds and runs with no
// CUDA toolchain at all.
#include <algorithm>
#include <iostream>
#include <random>
#include <vector>

#include "mge/cpu_ops.hpp"
#include "mge/model_io.hpp"
#include "mge/timer.hpp"

using namespace mge;

namespace {
void fill_random(Tensor2D& t, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < t.size(); ++i) t.data()[i] = dist(rng);
}
} // namespace

int main(int argc, char** argv) {
    std::mt19937 rng(42);
    const std::vector<int> sizes = {128, 256, 512, 1024};

    std::cout << "size,M,K,N,ms,gflops\n";
    for (int n : sizes) {
        Tensor2D A(n, n), B(n, n), C;
        fill_random(A, rng);
        fill_random(B, rng);

        HostTimer timer;
        timer.start();
        cpu::matmul(A, B, C);
        double ms = timer.stop_ms();

        double flops = 2.0 * n * n * n;
        double gflops = flops / (ms / 1000.0) / 1e9;
        std::cout << n << "," << n << "," << n << "," << n << "," << ms << "," << gflops << "\n";
    }

    if (argc > 1) {
        std::string model_path = argv[1];
        std::cerr << "Loading model from " << model_path << " for a CPU forward-pass benchmark...\n";
        MLPModel model = MLPModel::load(model_path);

        const int batch = 32;
        Tensor2D X(batch, model.layers.front().in_dim);
        fill_random(X, rng);

        HostTimer t2;
        t2.start();
        Tensor2D cur = X;
        for (size_t i = 0; i < model.layers.size(); ++i) {
            const auto& layer = model.layers[i];
            Tensor2D W(layer.in_dim, layer.out_dim);
            std::copy(layer.weight.begin(), layer.weight.end(), W.data());
            Tensor2D Z;
            cpu::matmul(cur, W, Z);
            bool apply_relu = (i + 1 < model.layers.size());
            cpu::add_bias_rows(Z, layer.bias, apply_relu);
            cur = std::move(Z);
        }
        cpu::softmax_rows_inplace(cur);
        double ms = t2.stop_ms();
        std::cerr << "CPU full forward pass (batch=" << batch << "): " << ms << " ms\n";
    }

    return 0;
}
