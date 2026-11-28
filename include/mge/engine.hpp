#pragma once
#include <vector>

#include "mge/cuda_utils.cuh"
#include "mge/model_io.hpp"

// Stage 4 (+5): a tiny GPU inference engine built directly on top of the
// matmul/activation kernels from stages 1-3. Engine runs one batch on one
// stream; BatchedEngine (batch_engine.hpp) runs many batches concurrently
// across several streams.
namespace mge::cuda {

struct LayerBuffers {
    DeviceBuffer<float> weight; // [in_dim, out_dim]
    DeviceBuffer<float> bias;   // [out_dim]
    int in_dim = 0;
    int out_dim = 0;
};

struct InferenceTiming {
    float h2d_ms = 0.0f;
    float compute_ms = 0.0f;
    float d2h_ms = 0.0f;
    float total_ms = 0.0f;
};

// Uploads every layer's weights/biases to device memory. Shared by Engine and
// BatchedEngine so both build the exact same device-side representation.
std::vector<LayerBuffers> upload_layers(const mge::MLPModel& model, int* max_hidden_dim_out = nullptr);

// Runs the full layer stack (matmul -> bias(+ReLU) for every layer, softmax on
// the last) on one stream, ping-ponging between in_buf/out_buf. Returns a
// pointer to whichever of the two buffers ends up holding the final output.
float* forward_layers(const std::vector<LayerBuffers>& layers, float* in_buf, float* out_buf, int batch,
                       cudaStream_t stream);

class Engine {
public:
    explicit Engine(const mge::MLPModel& model);

    // Runs inference for `batch` rows of host_input ([batch, input_dim()],
    // row-major) and writes [batch, output_dim()] softmax probabilities into
    // host_output. Returns a latency breakdown for the three phases.
    InferenceTiming infer(const float* host_input, int batch, float* host_output, cudaStream_t stream = 0);

    int input_dim() const;
    int output_dim() const;

private:
    std::vector<LayerBuffers> layers_;
    int max_hidden_dim_ = 0;
};

} // namespace mge::cuda
