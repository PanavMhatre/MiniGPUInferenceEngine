#pragma once
#include <chrono>

namespace mge {

// Host-side wall-clock timer (works with or without CUDA).
class HostTimer {
public:
    void start() { start_ = Clock::now(); }
    double stop_ms() {
        auto end = Clock::now();
        return std::chrono::duration<double, std::milli>(end - start_).count();
    }

private:
    using Clock = std::chrono::high_resolution_clock;
    Clock::time_point start_;
};

} // namespace mge
