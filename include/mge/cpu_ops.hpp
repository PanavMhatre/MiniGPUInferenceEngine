#pragma once
#include <vector>

#include "mge/tensor.hpp"

// Pure CPU reference implementation. This is the ground truth the CUDA kernels
// (stages 1-3) and the GPU engine (stages 4-5) are checked against.
namespace mge::cpu {

// C = A * B. Throws std::invalid_argument on a dimension mismatch.
void matmul(const Tensor2D& A, const Tensor2D& B, Tensor2D& C);

void relu_inplace(Tensor2D& X);

// X[i][j] += bias[j], optionally followed by ReLU. Mirrors the GPU engine's
// fused bias+activation step after each linear layer.
void add_bias_rows(Tensor2D& X, const std::vector<float>& bias, bool apply_relu);

// Numerically-stable row-wise softmax (subtract row max before exponentiating).
void softmax_rows_inplace(Tensor2D& X);

} // namespace mge::cpu
