#include <stdexcept>

#include "mge/cpu_ops.hpp"

namespace mge::cpu {

void matmul(const Tensor2D& A, const Tensor2D& B, Tensor2D& C) {
    if (A.cols() != B.rows()) {
        throw std::invalid_argument("matmul: inner dimensions mismatch");
    }
    const int M = A.rows();
    const int K = A.cols();
    const int N = B.cols();
    C.resize(M, N);

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += A.at(i, k) * B.at(k, j);
            }
            C.at(i, j) = acc;
        }
    }
}

} // namespace mge::cpu
