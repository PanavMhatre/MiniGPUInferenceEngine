#include <cmath>
#include <iostream>

#include "mge/cpu_ops.hpp"

using namespace mge;

int main() {
    Tensor2D A(2, 3), B(3, 2), C;
    float a_vals[6] = {1, 2, 3, 4, 5, 6};
    float b_vals[6] = {7, 8, 9, 10, 11, 12};
    for (int i = 0; i < 6; ++i) A.data()[i] = a_vals[i];
    for (int i = 0; i < 6; ++i) B.data()[i] = b_vals[i];

    cpu::matmul(A, B, C);

    // [1 2 3]   [7  8 ]   [ 58  64]
    // [4 5 6] * [9  10] = [139 154]
    //           [11 12]
    float expected[4] = {58, 64, 139, 154};
    for (int i = 0; i < 4; ++i) {
        if (std::fabs(C.data()[i] - expected[i]) > 1e-4f) {
            std::cerr << "matmul mismatch at " << i << ": got " << C.data()[i] << " expected " << expected[i]
                       << "\n";
            return 1;
        }
    }

    bool threw = false;
    try {
        Tensor2D bad(2, 2);
        Tensor2D out;
        cpu::matmul(A, bad, out); // 2x3 * 2x2 is an inner-dimension mismatch
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    if (!threw) {
        std::cerr << "matmul did not reject mismatched dimensions\n";
        return 1;
    }

    std::cout << "test_matmul_cpu: PASS\n";
    return 0;
}
