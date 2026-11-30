#include "ninfer/ops/moe_expert_cpu.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#define NINFER_CPU_EXPERT_X86 1
#endif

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

#if defined(NINFER_CPU_EXPERT_X86)
__attribute__((target("avx2,fma"))) void project_avx2(const BatchedNvfp4Weight& w, const float* x,
                                                       int tokens, float* output,
                                                       const std::atomic<bool>* cancelled) {
    const int rows = w.rows, columns = w.columns, groups = columns / 16;
    const float inverse_divisor = 1.0F / w.divisor_for(0);
    const auto* codes  = static_cast<const std::uint8_t*>(w.codes);
    const auto* scales = static_cast<const std::uint8_t*>(w.scales);
    const __m256i magnitude_lut = _mm256_castps_si256(
        _mm256_set_ps(6.0F, 4.0F, 3.0F, 2.0F, 1.5F, 1.0F, 0.5F, 0.0F));
    const __m256i nibble_mask   = _mm256_set1_epi32(8);
    const __m128i byte_mask     = _mm_set1_epi8(0x0f);

    std::fill(output, output + static_cast<std::size_t>(tokens) * rows, 0.0F);

    for (int row = 0; row < rows; ++row) {
        if (cancelled != nullptr && cancelled->load(std::memory_order_relaxed)) {
            throw CpuExpertCancelled();
        }
        struct Aligned32 {
            void operator()(void* p) const noexcept {
                ::operator delete(p, std::align_val_t(32));
            }
        };
        std::unique_ptr<__m256, Aligned32> accumulator(
            static_cast<__m256*>(::operator new(sizeof(__m256) * static_cast<std::size_t>(tokens),
                                                std::align_val_t(32))));
        for (int t = 0; t < tokens; ++t) { accumulator.get()[t] = _mm256_setzero_ps(); }
        const std::uint8_t* row_codes = codes + static_cast<std::size_t>(row) * (columns / 2);
        for (int group = 0; group < groups; ++group) {
            const float scale =
                e4m3fn(scales[w.scale_offset(row, group)]) * inverse_divisor;
            const __m256 scale_vector = _mm256_set1_ps(scale);
            const std::uint8_t* packed = row_codes + static_cast<std::size_t>(group) * 8;
            for (int half = 0; half < 2; ++half) {
                std::uint32_t word = 0;
                std::memcpy(&word, packed + 4 * half, sizeof(word));
                const __m128i bytes = _mm_cvtsi32_si128(static_cast<int>(word));
                const __m128i low  = _mm_and_si128(bytes, byte_mask);
                const __m128i high = _mm_and_si128(_mm_srli_epi16(bytes, 4), byte_mask);
                const __m128i nibbles = _mm_unpacklo_epi8(low, high);
                const __m256i index = _mm256_cvtepu8_epi32(nibbles);
                const __m256 magnitude = _mm256_permutevar8x32_ps(
                    _mm256_castsi256_ps(magnitude_lut), index);
                const __m256 sign = _mm256_castsi256_ps(
                    _mm256_slli_epi32(_mm256_and_si256(index, nibble_mask), 28));
                const __m256 weight = _mm256_mul_ps(_mm256_xor_ps(magnitude, sign), scale_vector);
                const int column = 16 * group + 8 * half;
                for (int t = 0; t < tokens; ++t) {
                    const float* token_x = x + static_cast<std::size_t>(t) * columns + column;
                    accumulator.get()[t] =
                        _mm256_fmadd_ps(weight, _mm256_loadu_ps(token_x), accumulator.get()[t]);
                }
            }
        }
        for (int t = 0; t < tokens; ++t) {
            float lanes[8];
            _mm256_storeu_ps(lanes, accumulator.get()[t]);
            float sum = 0.0F;
            for (int lane = 0; lane < 8; ++lane) { sum += lanes[lane]; }
            output[static_cast<std::size_t>(t) * rows + row] = sum;
        }
    }
}
#endif

bool avx2_supported() noexcept {
#if defined(NINFER_CPU_EXPERT_X86)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") != 0 && __builtin_cpu_supports("fma") != 0;
#else
    return false;
#endif
}

bool avx512vnni_supported() noexcept {
#if defined(NINFER_CPU_EXPERT_X86)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") != 0 && __builtin_cpu_supports("avx512bw") != 0 &&
           __builtin_cpu_supports("avx512vl") != 0 && __builtin_cpu_supports("avx512vnni") != 0;
#else
    return false;
#endif
}

CpuExpertBackend choose(CpuExpertBackend backend) noexcept {
    if (backend != CpuExpertBackend::Automatic) { return backend; }
    if (avx2_supported()) { return CpuExpertBackend::Avx2; }
    return CpuExpertBackend::Scalar;
}

} // namespace

bool cpu_expert_backend_available(CpuExpertBackend backend) noexcept {
    switch (backend) {
    case CpuExpertBackend::Automatic: return true;
    case CpuExpertBackend::Avx2: return avx2_supported();
    case CpuExpertBackend::Avx512Vnni: return avx512vnni_supported();
    default: return true;
    }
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
    auto run_projection = [&](const BatchedNvfp4Weight& w, const float* in, float* out) {
#if defined(NINFER_CPU_EXPERT_X86)
        if (backend == CpuExpertBackend::Avx2) {
            project_avx2(w, in, tokens, out, cancelled);
            return;
        }
#endif
        project(w, in, tokens, out, cancelled);
    };
    run_projection(weights.gate, workspace.input_.data(), workspace.gate_.data());
    run_projection(weights.up, workspace.input_.data(), workspace.middle_.data());

    const std::size_t middle_count = static_cast<std::size_t>(tokens) * kWidth;
    for (std::size_t i = 0; i < middle_count; ++i) {
        const float gate = workspace.gate_[i];
        workspace.middle_[i] *= gate / (1.0F + std::exp(-gate));
    }

    run_projection(weights.down, workspace.middle_.data(), y.data());
}

} // namespace ninfer::ops
