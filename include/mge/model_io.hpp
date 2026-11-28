#pragma once
#include <string>
#include <vector>

// Binary weight format shared between python/train_reference_model.py and this
// loader. Layout:
//   int32 magic            (must equal kMagic, see model_io.cpp)
//   int32 num_layers
//   per layer:
//     int32 in_dim
//     int32 out_dim
//     float32[in_dim * out_dim] weight   (row-major [in_dim][out_dim] -- already
//                                          transposed from PyTorch's [out,in]
//                                          nn.Linear layout so the engine can
//                                          feed it straight into matmul(X, W))
//     float32[out_dim] bias
namespace mge {

struct LinearLayer {
    int in_dim = 0;
    int out_dim = 0;
    std::vector<float> weight; // [in_dim, out_dim], row-major
    std::vector<float> bias;   // [out_dim]
};

struct MLPModel {
    std::vector<LinearLayer> layers;

    static MLPModel load(const std::string& path);
};

} // namespace mge
