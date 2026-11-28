#pragma once
#include <cuda_runtime.h>

#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

// CUDA-only utilities: error checking, an RAII device buffer, and an event-based
// GPU timer. Only ever included from .cu translation units (or headers that are
// themselves only included from .cu files), since it drags in <cuda_runtime.h>.

#define CUDA_CHECK(expr)                                                                 \
    do {                                                                                 \
        cudaError_t _mge_err = (expr);                                                   \
        if (_mge_err != cudaSuccess) {                                                   \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__,   \
                    cudaGetErrorString(_mge_err));                                       \
            throw std::runtime_error(std::string("CUDA error: ") +                       \
                                      cudaGetErrorString(_mge_err));                      \
        }                                                                                 \
    } while (0)

namespace mge::cuda {

// Move-only owning wrapper around a cudaMalloc'd device array. Guards against
// the "running out of GPU memory" edge case by turning a failed cudaMalloc into
// a descriptive exception instead of a null pointer someone forgets to check.
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t count) { allocate(count); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept { *this = std::move(other); }
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            release();
            ptr_ = other.ptr_;
            count_ = other.count_;
            other.ptr_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }

    ~DeviceBuffer() { release(); }

    void allocate(size_t count) {
        release();
        cudaError_t err = cudaMalloc(&ptr_, count * sizeof(T));
        if (err != cudaSuccess) {
            throw std::runtime_error("cudaMalloc failed for " + std::to_string(count * sizeof(T)) +
                                      " bytes: " + cudaGetErrorString(err));
        }
        count_ = count;
    }

    void release() {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            count_ = 0;
        }
    }

    void copy_from_host(const T* host_ptr, size_t count, cudaStream_t stream = 0) {
        CUDA_CHECK(cudaMemcpyAsync(ptr_, host_ptr, count * sizeof(T), cudaMemcpyHostToDevice, stream));
    }

    void copy_to_host(T* host_ptr, size_t count, cudaStream_t stream = 0) const {
        CUDA_CHECK(cudaMemcpyAsync(host_ptr, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
    }

    T* data() { return ptr_; }
    const T* data() const { return ptr_; }
    size_t count() const { return count_; }

private:
    T* ptr_ = nullptr;
    size_t count_ = 0;
};

// Wall-clock-on-the-GPU timer via cudaEvent_t. stop_ms() synchronizes on the
// stop event, so only use it for phase-by-phase breakdowns on a single stream,
// never to time multiple concurrently-running streams (that would serialize
// them). BatchedEngine times concurrent streams with mge::HostTimer instead.
class CudaEventTimer {
public:
    CudaEventTimer() {
        cudaEventCreate(&start_);
        cudaEventCreate(&stop_);
    }
    ~CudaEventTimer() {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }

    void start(cudaStream_t stream = 0) { cudaEventRecord(start_, stream); }

    float stop_ms(cudaStream_t stream = 0) {
        cudaEventRecord(stop_, stream);
        cudaEventSynchronize(stop_);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start_, stop_);
        return ms;
    }

private:
    cudaEvent_t start_{};
    cudaEvent_t stop_{};
};

} // namespace mge::cuda
