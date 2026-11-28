#include <cmath>
#include <iostream>

#include "mge/cpu_ops.hpp"

using namespace mge;

int main() {
    Tensor2D X(2, 3);
    float vals[6] = {-1.0f, 0.0f, 2.0f, -5.0f, 3.0f, 0.5f};
    for (int i = 0; i < 6; ++i) X.data()[i] = vals[i];

    Tensor2D relu_x = X;
    cpu::relu_inplace(relu_x);
    for (size_t i = 0; i < relu_x.size(); ++i) {
        if (relu_x.data()[i] < 0.0f) {
            std::cerr << "relu produced a negative value\n";
            return 1;
        }
    }
    if (relu_x.at(0, 0) != 0.0f || relu_x.at(0, 2) != 2.0f) {
        std::cerr << "relu produced an unexpected value\n";
        return 1;
    }

    Tensor2D bias_x = X;
    cpu::add_bias_rows(bias_x, {10.0f, 20.0f, 30.0f}, /*apply_relu=*/false);
    if (std::fabs(bias_x.at(0, 0) - 9.0f) > 1e-5f || std::fabs(bias_x.at(1, 1) - 23.0f) > 1e-5f) {
        std::cerr << "add_bias_rows produced an unexpected value\n";
        return 1;
    }

    Tensor2D sm_x = X;
    cpu::softmax_rows_inplace(sm_x);
    for (int r = 0; r < sm_x.rows(); ++r) {
        float sum = 0.0f;
        for (int c = 0; c < sm_x.cols(); ++c) {
            float v = sm_x.at(r, c);
            if (v < 0.0f || v > 1.0f) {
                std::cerr << "softmax output out of [0,1] range\n";
                return 1;
            }
            sum += v;
        }
        if (std::fabs(sum - 1.0f) > 1e-4f) {
            std::cerr << "softmax row " << r << " does not sum to 1: " << sum << "\n";
            return 1;
        }
    }

    std::cout << "test_activations_cpu: PASS\n";
    return 0;
}
