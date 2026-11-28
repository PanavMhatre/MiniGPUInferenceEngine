#include <algorithm>
#include <stdexcept>

#include "mge/cuda_kernels.cuh"
#include "mge/engine.hpp"

namespace mge::cuda {

std::vector<LayerBuffers> upload_layers(const mge::MLPModel& model, int* max_hidden_dim_out) {
    if (model.layers.empty()) throw std::runtime_error("upload_layers: model has no layers");

    std::vector<LayerBuffers> layers;
    layers.reserve(model.layers.size());
    int max_hidden_dim = 0;

    for (const auto& layer : model.layers) {
        LayerBuffers lb;
        lb.in_dim = layer.in_dim;
        lb.out_dim = layer.out_dim;
        lb.weight.allocate(static_cast<size_t>(layer.in_dim) * layer.out_dim);
        lb.bias.allocate(layer.out_dim);
        lb.weight.copy_from_host(layer.weight.data(), layer.weight.size());
        lb.bias.copy_from_host(layer.bias.data(), layer.bias.size());
        max_hidden_dim = std::max({max_hidden_dim, lb.in_dim, lb.out_dim});
        layers.push_back(std::move(lb));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    if (max_hidden_dim_out) *max_hidden_dim_out = max_hidden_dim;
    return layers;
}

float* forward_layers(const std::vector<LayerBuffers>& layers, float* in_buf, float* out_buf, int batch,
                       cudaStream_t stream) {
    float* cur_in = in_buf;
    float* cur_out = out_buf;
    int cur_dim = layers.front().in_dim;

    for (size_t i = 0; i < layers.size(); ++i) {
        const auto& layer = layers[i];
        matmul_optimized(cur_in, layer.weight.data(), cur_out, batch, cur_dim, layer.out_dim, stream);
        bool apply_relu = (i + 1 < layers.size());
        add_bias_rows(cur_out, layer.bias.data(), batch, layer.out_dim, apply_relu, stream);
        std::swap(cur_in, cur_out);
        cur_dim = layer.out_dim;
    }
    softmax_rows(cur_in, batch, layers.back().out_dim, stream);
    return cur_in;
}

Engine::Engine(const mge::MLPModel& model) { layers_ = upload_layers(model, &max_hidden_dim_); }

int Engine::input_dim() const { return layers_.front().in_dim; }
int Engine::output_dim() const { return layers_.back().out_dim; }

InferenceTiming Engine::infer(const float* host_input, int batch, float* host_output, cudaStream_t stream) {
    InferenceTiming timing;
    CudaEventTimer total_timer;
    CudaEventTimer phase_timer;
    total_timer.start(stream);

    const int in_dim = input_dim();
    const int out_dim = output_dim();

    DeviceBuffer<float> buf_a(static_cast<size_t>(batch) * max_hidden_dim_);
    DeviceBuffer<float> buf_b(static_cast<size_t>(batch) * max_hidden_dim_);

    phase_timer.start(stream);
    buf_a.copy_from_host(host_input, static_cast<size_t>(batch) * in_dim, stream);
    timing.h2d_ms = phase_timer.stop_ms(stream);

    phase_timer.start(stream);
    float* result = forward_layers(layers_, buf_a.data(), buf_b.data(), batch, stream);
    timing.compute_ms = phase_timer.stop_ms(stream);

    phase_timer.start(stream);
    CUDA_CHECK(cudaMemcpyAsync(host_output, result, static_cast<size_t>(batch) * out_dim * sizeof(float),
                                cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    timing.d2h_ms = phase_timer.stop_ms(stream);

    timing.total_ms = total_timer.stop_ms(stream);
    return timing;
}

} // namespace mge::cuda
