// Benchmarks stage 4 (single-stream Engine latency/throughput across batch
// sizes) and stage 5 (BatchedEngine throughput scaling with concurrent
// streams, for a workload of many small independent requests). Writes
// latency_vs_batch.csv and stream_scaling.csv in the current directory --
// run from results/ (see scripts/run_all_benchmarks.sh) and feed them to
// benchmarks/plot_results.py.
#include <fstream>
#include <iostream>
#include <random>
#include <vector>

#include "mge/batch_engine.hpp"
#include "mge/engine.hpp"
#include "mge/model_io.hpp"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: bench_inference <model_weights.bin>\n";
        return 1;
    }
    mge::MLPModel model = mge::MLPModel::load(argv[1]);
    mge::cuda::Engine engine(model);

    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::ofstream latency_csv("latency_vs_batch.csv");
    latency_csv << "batch,total_ms,throughput_samples_per_sec\n";

    std::cout << "== single-stream latency/throughput across batch sizes ==\n";
    for (int batch : {1, 4, 16, 64, 256, 1024}) {
        std::vector<float> input(static_cast<size_t>(batch) * engine.input_dim());
        for (auto& v : input) v = dist(rng);
        std::vector<float> output(static_cast<size_t>(batch) * engine.output_dim());

        engine.infer(input.data(), batch, output.data()); // warmup

        const int trials = 20;
        double total_ms = 0.0;
        for (int t = 0; t < trials; ++t) {
            auto timing = engine.infer(input.data(), batch, output.data());
            total_ms += timing.total_ms;
        }
        double avg_ms = total_ms / trials;
        double throughput = batch / (avg_ms / 1000.0);
        std::cout << "  batch=" << batch << " avg_ms=" << avg_ms << " throughput=" << throughput
                   << " samples/sec\n";
        latency_csv << batch << "," << avg_ms << "," << throughput << "\n";
    }
    latency_csv.close();

    std::ofstream stream_csv("stream_scaling.csv");
    stream_csv << "num_streams,num_requests,request_batch,wall_ms,throughput_samples_per_sec\n";

    std::cout << "\n== concurrent multi-stream throughput (many small requests) ==\n";
    const int request_batch = 8;
    const int num_requests = 64;
    for (int num_streams : {1, 2, 4, 8}) {
        mge::cuda::BatchedEngine batched(model, num_streams, request_batch);

        std::vector<std::vector<float>> inputs_storage(num_requests);
        std::vector<std::vector<float>> outputs_storage(num_requests);
        std::vector<const float*> inputs(num_requests);
        std::vector<float*> outputs(num_requests);
        std::vector<int> batch_sizes(num_requests, request_batch);

        for (int i = 0; i < num_requests; ++i) {
            inputs_storage[i].resize(static_cast<size_t>(request_batch) * batched.input_dim());
            for (auto& v : inputs_storage[i]) v = dist(rng);
            outputs_storage[i].resize(static_cast<size_t>(request_batch) * batched.output_dim());
            inputs[i] = inputs_storage[i].data();
            outputs[i] = outputs_storage[i].data();
        }

        batched.infer_many(inputs, batch_sizes, outputs); // warmup
        double wall_ms = batched.infer_many(inputs, batch_sizes, outputs);

        double total_samples = static_cast<double>(num_requests) * request_batch;
        double throughput = total_samples / (wall_ms / 1000.0);
        std::cout << "  streams=" << num_streams << " wall_ms=" << wall_ms << " throughput=" << throughput
                   << " samples/sec\n";
        stream_csv << num_streams << "," << num_requests << "," << request_batch << "," << wall_ms << ","
                   << throughput << "\n";
    }
    stream_csv.close();

    return 0;
}
