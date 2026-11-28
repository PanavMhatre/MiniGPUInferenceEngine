#pragma once
#include <vector>

#include "mge/engine.hpp"

// Stage 5: batching + concurrent execution. BatchedEngine holds N independent
// CUDA streams, each with its own scratch device memory and pinned host
// staging buffers, and dispatches many independent inference requests across
// them so H2D copy / compute / D2H copy for one request can overlap with
// another's.
namespace mge::cuda {

struct StreamContext {
    cudaStream_t stream{};
    DeviceBuffer<float> scratch_a;
    DeviceBuffer<float> scratch_b;
    float* pinned_input = nullptr;
    float* pinned_output = nullptr;
};

class BatchedEngine {
public:
    BatchedEngine(const mge::MLPModel& model, int num_streams, int max_batch_per_stream);
    BatchedEngine(const BatchedEngine&) = delete;
    BatchedEngine& operator=(const BatchedEngine&) = delete;
    ~BatchedEngine();

    // Runs inputs.size() independent requests (each up to max_batch_per_stream
    // rows) across the stream pool, processed in rounds of num_streams
    // requests at a time so concurrently-issued requests never share a pinned
    // host buffer. Returns total wall-clock time in milliseconds.
    double infer_many(const std::vector<const float*>& inputs, const std::vector<int>& batch_sizes,
                       std::vector<float*>& outputs);

    int input_dim() const { return layers_.front().in_dim; }
    int output_dim() const { return layers_.back().out_dim; }

private:
    std::vector<LayerBuffers> layers_;
    std::vector<StreamContext> contexts_;
    int max_batch_per_stream_;
};

} // namespace mge::cuda
