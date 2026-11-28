#pragma once
#include <cstddef>
#include <vector>

namespace mge {

// Minimal row-major host-side 2D float tensor used by the CPU reference path.
class Tensor2D {
public:
    Tensor2D() = default;
    Tensor2D(int rows, int cols)
        : rows_(rows), cols_(cols), data_(static_cast<size_t>(rows) * cols, 0.0f) {}

    int rows() const { return rows_; }
    int cols() const { return cols_; }
    size_t size() const { return data_.size(); }

    float* data() { return data_.data(); }
    const float* data() const { return data_.data(); }

    float& at(int r, int c) { return data_[static_cast<size_t>(r) * cols_ + c]; }
    float at(int r, int c) const { return data_[static_cast<size_t>(r) * cols_ + c]; }

    void resize(int rows, int cols) {
        rows_ = rows;
        cols_ = cols;
        data_.assign(static_cast<size_t>(rows) * cols, 0.0f);
    }

private:
    int rows_ = 0;
    int cols_ = 0;
    std::vector<float> data_;
};

} // namespace mge
