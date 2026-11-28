// Writes a tiny 2-layer model in the exact binary format
// python/train_reference_model.py produces (see include/mge/model_io.hpp),
// loads it back with MLPModel::load, and runs the same matmul -> bias(+ReLU)
// -> ... -> softmax composition that both the CPU benchmark and the CUDA
// engine's forward_layers() use, checking against hand-computed values.
// This is the one piece of stage 4 (model I/O + forward-pass composition)
// that's fully verifiable without a GPU or PyTorch.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>

#include "mge/cpu_ops.hpp"
#include "mge/model_io.hpp"

using namespace mge;

namespace {
constexpr int32_t kMagic = 0x3147454D; // must match src/cpu/model_io.cpp

void write_layer(std::ofstream& f, int in_dim, int out_dim, const std::vector<float>& weight,
                  const std::vector<float>& bias) {
    int32_t in32 = in_dim, out32 = out_dim;
    f.write(reinterpret_cast<const char*>(&in32), sizeof(in32));
    f.write(reinterpret_cast<const char*>(&out32), sizeof(out32));
    f.write(reinterpret_cast<const char*>(weight.data()), weight.size() * sizeof(float));
    f.write(reinterpret_cast<const char*>(bias.data()), bias.size() * sizeof(float));
}
} // namespace

int main() {
    const std::string path = "test_model_roundtrip_tmp.bin";

    // Two 2x2 identity layers (row-major [in][out], matching model_io.hpp's
    // documented layout) with zero bias, so the forward pass is: relu(x) then
    // identity, i.e. the only nonlinearity is the ReLU after layer 0.
    {
        std::ofstream f(path, std::ios::binary);
        int32_t magic = kMagic;
        int32_t num_layers = 2;
        f.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        f.write(reinterpret_cast<const char*>(&num_layers), sizeof(num_layers));
        write_layer(f, 2, 2, {1, 0, 0, 1}, {0, 0});
        write_layer(f, 2, 2, {1, 0, 0, 1}, {0, 0});
    }

    MLPModel model = MLPModel::load(path);
    std::remove(path.c_str());

    if (model.layers.size() != 2 || model.layers[0].in_dim != 2 || model.layers[0].out_dim != 2) {
        std::cerr << "loaded model has unexpected shape\n";
        return 1;
    }

    Tensor2D X(2, 2);
    // row 0: [1, -1], row 1: [2, 3]
    X.at(0, 0) = 1.0f;
    X.at(0, 1) = -1.0f;
    X.at(1, 0) = 2.0f;
    X.at(1, 1) = 3.0f;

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

    // Expected: relu([1,-1])=[1,0] -> identity -> softmax([1,0])
    //           relu([2,3])=[2,3]  -> identity -> softmax([2,3])
    float expected[4] = {0.7310586f, 0.2689414f, 0.2689414f, 0.7310586f};
    for (int i = 0; i < 4; ++i) {
        if (std::fabs(cur.data()[i] - expected[i]) > 1e-5f) {
            std::cerr << "forward pass mismatch at " << i << ": got " << cur.data()[i] << " expected "
                       << expected[i] << "\n";
            return 1;
        }
    }

    std::cout << "test_model_io_roundtrip: PASS\n";
    return 0;
}
