#include "ninfer/ops/moe_expert_cpu.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace ninfer::ops {
namespace {

constexpr int kHidden = 2560;
constexpr int kWidth  = 640;

float e2m1(std::uint8_t code) noexcept {
    constexpr float kMagnitudes[8] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
    return (code & 8U) != 0 ? -kMagnitudes[code & 7U] : kMagnitudes[code & 7U];
}

float e4m3fn(std::uint8_t storage) noexcept {
    const unsigned exponent = (storage >> 3) & 0x0fU, mantissa = storage & 7U;
    if (exponent == 15U && mantissa == 7U) { return std::numeric_limits<float>::quiet_NaN(); }
    const unsigned bits =
        exponent == 0
            ? std::bit_cast<std::uint32_t>(static_cast<float>(mantissa) * 0.001953125F)
            : ((exponent + 120U) << 23) | (mantissa << 20);
    return std::bit_cast<float>(bits | (static_cast<unsigned>(storage & 0x80U) << 24));
}

void validate(const BatchedNvfp4Weight& w, int rows, int columns) {
    if (w.qtype != QType::NVFP4 || w.layout != QuantLayout::BatchedBlockScaleK16M128x4 ||
        w.group_size != 16 || w.matrices != 1 || w.rows != rows || w.columns != columns ||
        rows % 128 != 0 || columns % 64 != 0 || w.codes == nullptr || w.scales == nullptr ||
        w.divisors == nullptr) {
        throw std::invalid_argument("CPU expert: invalid NVFP4 projection view");
    }
    const float divisor = w.divisor_for(0);
    if (!std::isfinite(divisor) || divisor == 0.0F) {
        throw std::invalid_argument("CPU expert: invalid NVFP4 weight divisor");
    }
}

void project(const BatchedNvfp4Weight& w, const float* x, int tokens, float* output,
             const std::atomic<bool>* cancelled) {
    const int rows = w.rows, columns = w.columns, groups = columns / 16;
    const float inverse_divisor = 1.0F / w.divisor_for(0);
    const auto* codes  = static_cast<const std::uint8_t*>(w.codes);
    const auto* scales = static_cast<const std::uint8_t*>(w.scales);
    std::fill(output, output + static_cast<std::size_t>(tokens) * rows, 0.0F);

    for (int row = 0; row < rows; ++row) {
        if (cancelled != nullptr && cancelled->load(std::memory_order_relaxed)) {
            throw CpuExpertCancelled();
        }
        const std::uint8_t* row_codes = codes + static_cast<std::size_t>(row) * (columns / 2);
        for (int group = 0; group < groups; ++group) {
            const float scale = e4m3fn(scales[w.scale_offset(row, group)]) * inverse_divisor;
            const std::uint8_t* packed = row_codes + static_cast<std::size_t>(group) * 8;
            const int column = 16 * group;
            for (int byte = 0; byte < 8; ++byte) {
                const float low  = e2m1(packed[byte] & 0x0fU) * scale;
                const float high = e2m1(packed[byte] >> 4) * scale;
                for (int t = 0; t < tokens; ++t) {
                    const float* token_x = x + static_cast<std::size_t>(t) * columns;
                    float& target = output[static_cast<std::size_t>(t) * rows + row];
                    target += low * token_x[column + 2 * byte];
                    target += high * token_x[column + 2 * byte + 1];
                }
            }
        }
    }
}

CpuExpertBackend choose(CpuExpertBackend backend) noexcept {
    return backend == CpuExpertBackend::Automatic ? CpuExpertBackend::Scalar : backend;
}

} // namespace

bool cpu_expert_backend_available(CpuExpertBackend backend) noexcept {
    return backend == CpuExpertBackend::Automatic || backend == CpuExpertBackend::Scalar;
}

const char* cpu_expert_backend_name(CpuExpertBackend backend) noexcept {
    switch (backend) {
    case CpuExpertBackend::Avx2: return "avx2";
    case CpuExpertBackend::Avx512Vnni: return "avx512-vnni";
    default: return "scalar";
    }
}

CpuExpertWorkspace::CpuExpertWorkspace(std::uint32_t token_capacity) : capacity_(token_capacity) {
    if (capacity_ == 0 || capacity_ > 65535) {
        throw std::invalid_argument("CPU expert: capacity must be 1..65535");
    }
    input_.resize(static_cast<std::size_t>(capacity_) * kHidden);
    gate_.resize(static_cast<std::size_t>(capacity_) * kWidth);
    middle_.resize(gate_.size());
}

void moe_expert_cpu(std::span<const std::uint16_t> x, const CpuExpertWeights& weights,
                    CpuExpertWorkspace& workspace, std::span<float> y, CpuExpertBackend backend,
                    const std::atomic<bool>* cancelled) {
    if (cancelled != nullptr && cancelled->load(std::memory_order_relaxed)) {
        throw CpuExpertCancelled();
    }
    if (x.empty() || x.size() % kHidden != 0 || y.size() != x.size() ||
        x.size() / kHidden > workspace.capacity()) {
        throw std::invalid_argument("CPU expert: input, output or workspace shape mismatch");
    }
    validate(weights.gate, kWidth, kHidden);
    validate(weights.up, kWidth, kHidden);
    validate(weights.down, kHidden, kWidth);
    backend = choose(backend);
    if (!cpu_expert_backend_available(backend)) {
        throw std::invalid_argument("CPU expert: unsupported CPU backend");
    }

    const int tokens = static_cast<int>(x.size() / kHidden);
    for (std::size_t i = 0; i < x.size(); ++i) {
        workspace.input_[i] = std::bit_cast<float>(static_cast<std::uint32_t>(x[i]) << 16);
    }
    project(weights.gate, workspace.input_.data(), tokens, workspace.gate_.data(), cancelled);
    project(weights.up, workspace.input_.data(), tokens, workspace.middle_.data(), cancelled);

    const std::size_t middle_count = static_cast<std::size_t>(tokens) * kWidth;
    for (std::size_t i = 0; i < middle_count; ++i) {
        const float gate = workspace.gate_[i];
        workspace.middle_[i] *= gate / (1.0F + std::exp(-gate));
    }

    project(weights.down, workspace.middle_.data(), tokens, y.data(), cancelled);
}

} // namespace ninfer::ops
