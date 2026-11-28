#include <algorithm>
#include <stdexcept>

#include "mge/batch_engine.hpp"
#include "mge/cuda_kernels.cuh"
#include "mge/timer.hpp"

namespace mge::cuda {

BatchedEngine::BatchedEngine(const mge::MLPModel& model, int num_streams, int max_batch_per_stream)
    : max_batch_per_stream_(max_batch_per_stream) {
    int max_hidden_dim = 0;
    layers_ = upload_layers(model, &max_hidden_dim);

    contexts_.resize(num_streams);
    for (auto& ctx : contexts_) {
        CUDA_CHECK(cudaStreamCreate(&ctx.stream));
        ctx.scratch_a.allocate(static_cast<size_t>(max_batch_per_stream) * max_hidden_dim);
        ctx.scratch_b.allocate(static_cast<size_t>(max_batch_per_stream) * max_hidden_dim);
        CUDA_CHECK(cudaMallocHost(
            &ctx.pinned_input, static_cast<size_t>(max_batch_per_stream) * layers_.front().in_dim * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(
            &ctx.pinned_output, static_cast<size_t>(max_batch_per_stream) * layers_.back().out_dim * sizeof(float)));
    }
}

BatchedEngine::~BatchedEngine() {
    for (auto& ctx : contexts_) {
        if (ctx.pinned_input) cudaFreeHost(ctx.pinned_input);
        if (ctx.pinned_output) cudaFreeHost(ctx.pinned_output);
        if (ctx.stream) cudaStreamDestroy(ctx.stream);
    }
}

double BatchedEngine::infer_many(const std::vector<const float*>& inputs, const std::vector<int>& batch_sizes,
                                  std::vector<float*>& outputs) {
    if (inputs.size() != batch_sizes.size() || inputs.size() != outputs.size()) {
        throw std::runtime_error("BatchedEngine::infer_many: size mismatch");
    }
    const int in_dim = input_dim();
    const int out_dim = output_dim();
    const size_t n = inputs.size();
    const size_t num_streams = contexts_.size();

    mge::HostTimer wall;
    wall.start();

    // Processed in rounds of `num_streams` concurrent requests: within a
    // round every stream's pinned buffer is written once (host-side) *before*
    // its async H2D copy is issued, and is only reused in the next round
    // after that round's streams are synchronized. That keeps genuinely
    // concurrent requests (within a round) safe without serializing the
    // whole workload.
    for (size_t round_start = 0; round_start < n; round_start += num_streams) {
        const size_t round_end = std::min(n, round_start + num_streams);

        for (size_t i = round_start; i < round_end; ++i) {
            const size_t s = i - round_start;
            auto& ctx = contexts_[s];
            const int batch = batch_sizes[i];
            if (batch > max_batch_per_stream_) {
                throw std::runtime_error("BatchedEngine::infer_many: batch exceeds max_batch_per_stream");
            }

            std::copy(inputs[i], inputs[i] + static_cast<size_t>(batch) * in_dim, ctx.pinned_input);
            CUDA_CHECK(cudaMemcpyAsync(ctx.scratch_a.data(), ctx.pinned_input,
                                        static_cast<size_t>(batch) * in_dim * sizeof(float), cudaMemcpyHostToDevice,
                                        ctx.stream));

            float* result = forward_layers(layers_, ctx.scratch_a.data(), ctx.scratch_b.data(), batch, ctx.stream);

            CUDA_CHECK(cudaMemcpyAsync(ctx.pinned_output, result,
                                        static_cast<size_t>(batch) * out_dim * sizeof(float), cudaMemcpyDeviceToHost,
                                        ctx.stream));
        }

        for (size_t s = 0; s < (round_end - round_start); ++s) {
            CUDA_CHECK(cudaStreamSynchronize(contexts_[s].stream));
        }

        for (size_t i = round_start; i < round_end; ++i) {
            const size_t s = i - round_start;
            const int batch = batch_sizes[i];
            std::copy(contexts_[s].pinned_output, contexts_[s].pinned_output + static_cast<size_t>(batch) * out_dim,
                       outputs[i]);
        }
    }

    return wall.stop_ms();
}

} // namespace mge::cuda
