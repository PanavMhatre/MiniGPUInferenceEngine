// CLI entry point for stage 4: loads a trained model and runs the GPU engine
// on a batch of inputs (random by default, or read from a raw float32 file
// produced by python/generate_test_vectors.py), optionally dumping raw
// float32 predictions to a file for python/compare_correctness.py.
#include <cstdio>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "mge/engine.hpp"
#include "mge/model_io.hpp"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: run_inference <model_weights.bin> [batch_size] [output.bin] [input.bin]\n";
        return 1;
    }
    const std::string model_path = argv[1];
    const int batch = (argc > 2) ? std::stoi(argv[2]) : 8;

    mge::MLPModel model = mge::MLPModel::load(model_path);
    mge::cuda::Engine engine(model);

    std::vector<float> input(static_cast<size_t>(batch) * engine.input_dim());
    if (argc > 4) {
        const std::string in_path = argv[4];
        FILE* f = fopen(in_path.c_str(), "rb");
        if (!f) {
            std::cerr << "failed to open " << in_path << " for reading\n";
            return 1;
        }
        size_t n = fread(input.data(), sizeof(float), input.size(), f);
        fclose(f);
        if (n != input.size()) {
            std::cerr << "input file " << in_path << " has fewer than batch*input_dim floats\n";
            return 1;
        }
    } else {
        std::mt19937 rng(123);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto& v : input) v = dist(rng);
    }

    std::vector<float> output(static_cast<size_t>(batch) * engine.output_dim());
    auto timing = engine.infer(input.data(), batch, output.data());

    std::cout << "batch=" << batch << " h2d_ms=" << timing.h2d_ms << " compute_ms=" << timing.compute_ms
              << " d2h_ms=" << timing.d2h_ms << " total_ms=" << timing.total_ms << "\n";

    for (int b = 0; b < std::min(batch, 4); ++b) {
        std::cout << "sample " << b << " probs:";
        for (int c = 0; c < engine.output_dim(); ++c) {
            std::cout << " " << output[static_cast<size_t>(b) * engine.output_dim() + c];
        }
        std::cout << "\n";
    }

    if (argc > 3) {
        const std::string out_path = argv[3];
        FILE* f = fopen(out_path.c_str(), "wb");
        if (!f) {
            std::cerr << "failed to open " << out_path << " for writing\n";
            return 1;
        }
        fwrite(output.data(), sizeof(float), output.size(), f);
        fclose(f);
        std::cerr << "Wrote raw float32 output to " << out_path << "\n";
    }

    return 0;
}
