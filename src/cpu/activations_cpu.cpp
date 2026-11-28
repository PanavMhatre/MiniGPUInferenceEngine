#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "mge/cpu_ops.hpp"

namespace mge::cpu {

void relu_inplace(Tensor2D& X) {
    for (int i = 0; i < X.rows(); ++i) {
        for (int j = 0; j < X.cols(); ++j) {
            X.at(i, j) = std::max(0.0f, X.at(i, j));
        }
    }
}

void add_bias_rows(Tensor2D& X, const std::vector<float>& bias, bool apply_relu) {
    if (static_cast<int>(bias.size()) != X.cols()) {
        throw std::invalid_argument("add_bias_rows: bias size mismatch");
    }
    for (int i = 0; i < X.rows(); ++i) {
        for (int j = 0; j < X.cols(); ++j) {
            float v = X.at(i, j) + bias[j];
            X.at(i, j) = apply_relu ? std::max(0.0f, v) : v;
        }
    }
}

void softmax_rows_inplace(Tensor2D& X) {
    for (int i = 0; i < X.rows(); ++i) {
        float row_max = X.at(i, 0);
        for (int j = 1; j < X.cols(); ++j) {
            row_max = std::max(row_max, X.at(i, j));
        }
        float sum = 0.0f;
        for (int j = 0; j < X.cols(); ++j) {
            float e = std::exp(X.at(i, j) - row_max);
            X.at(i, j) = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        for (int j = 0; j < X.cols(); ++j) {
            X.at(i, j) *= inv;
        }
    }
}

} // namespace mge::cpu
