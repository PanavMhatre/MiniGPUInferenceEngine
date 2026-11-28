#include <cstdint>
#include <fstream>
#include <stdexcept>

#include "mge/model_io.hpp"

namespace mge {

namespace {
// Must match MAGIC in python/train_reference_model.py.
constexpr int32_t kMagic = 0x3147454D;

template <typename T>
void read_raw(std::ifstream& f, T& value) {
    f.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!f) throw std::runtime_error("model_io: unexpected EOF while reading header");
}
} // namespace

MLPModel MLPModel::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("model_io: cannot open model file: " + path);

    int32_t magic = 0;
    read_raw(f, magic);
    if (magic != kMagic) {
        throw std::runtime_error("model_io: bad magic number in " + path +
                                  " (did you run python/train_reference_model.py?)");
    }

    int32_t num_layers = 0;
    read_raw(f, num_layers);
    if (num_layers <= 0 || num_layers > 64) {
        throw std::runtime_error("model_io: implausible layer count in " + path);
    }

    MLPModel model;
    model.layers.resize(num_layers);
    for (auto& layer : model.layers) {
        int32_t in_dim = 0;
        int32_t out_dim = 0;
        read_raw(f, in_dim);
        read_raw(f, out_dim);
        if (in_dim <= 0 || out_dim <= 0) {
            throw std::runtime_error("model_io: invalid layer dims in " + path);
        }
        layer.in_dim = in_dim;
        layer.out_dim = out_dim;

        layer.weight.resize(static_cast<size_t>(in_dim) * out_dim);
        f.read(reinterpret_cast<char*>(layer.weight.data()),
               static_cast<std::streamsize>(layer.weight.size() * sizeof(float)));

        layer.bias.resize(out_dim);
        f.read(reinterpret_cast<char*>(layer.bias.data()),
               static_cast<std::streamsize>(layer.bias.size() * sizeof(float)));

        if (!f) throw std::runtime_error("model_io: unexpected EOF while reading layer data in " + path);
    }
    return model;
}

} // namespace mge
