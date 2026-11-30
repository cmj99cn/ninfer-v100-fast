#include "ninfer/ops/moe_expert_cpu.h"

#include "ops/op_check.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;

namespace {

constexpr int kHidden = 2560;
constexpr int kWidth  = 640;

constexpr ninfer::test::ReductionCriterion kCriterion{3.0e-5, 1.0e-2, 3.0e-5};
double g_worst_relative_l2 = 0.0;

struct Rng {
    std::uint64_t state;
    explicit Rng(std::uint64_t seed) : state(seed) {}
    std::uint64_t next() noexcept {
        state += 0x9e3779b97f4a7c15ULL;
        std::uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    std::uint32_t below(std::uint32_t bound) noexcept {
        return static_cast<std::uint32_t>(next() % bound);
    }
};

double oracle_e2m1(std::uint8_t code) {
    constexpr double kMagnitudes[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double magnitude = kMagnitudes[code & 7U];
    return (code & 8U) != 0 ? -magnitude : magnitude;
}

double oracle_e4m3fn(std::uint8_t storage) {
    const bool negative = (storage & 0x80U) != 0;
    const unsigned exponent = (storage >> 3) & 15U, mantissa = storage & 7U;
    if (exponent == 15U && mantissa == 7U) {
        throw std::invalid_argument("oracle: E4M3FN NaN scale");
    }
    const double magnitude =
        exponent == 0 ? std::ldexp(static_cast<double>(mantissa), -9)
                      : (1.0 + static_cast<double>(mantissa) / 8.0) *
                            std::ldexp(1.0, static_cast<int>(exponent) - 7);
    return negative ? -magnitude : magnitude;
}

double oracle_bf16(std::uint16_t bits) {
    const bool negative = (bits & 0x8000U) != 0;
    const unsigned exponent = (bits >> 7) & 0xffU, mantissa = bits & 0x7fU;
    if (exponent == 255U) {
        throw std::invalid_argument("oracle: nonfinite BF16 activation");
    }
    const double magnitude =
        exponent == 0 ? std::ldexp(static_cast<double>(mantissa), -133)
                      : std::ldexp(1.0 + static_cast<double>(mantissa) / 128.0,
                                   static_cast<int>(exponent) - 127);
    return negative ? -magnitude : magnitude;
}

std::uint16_t bf16_from_float(float value) {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

std::size_t oracle_scale_offset(int row, int group, int columns) {
    return (static_cast<std::size_t>(row / 128) * static_cast<std::size_t>(columns / 64) +
            static_cast<std::size_t>(group / 4)) *
               512U +
           static_cast<std::size_t>(row % 32) * 16U +
           static_cast<std::size_t>((row % 128) / 32) * 4U +
           static_cast<std::size_t>(group % 4);
}

struct MatrixFixture {
    int rows = 0, columns = 0;
    float divisor = 1.0F;
    std::vector<std::uint8_t> codes, scales;

    [[nodiscard]] BatchedNvfp4Weight view() const {
        BatchedNvfp4Weight weight;
        weight.payload        = codes.data();
        weight.payload_bytes  = codes.size() + scales.size() + sizeof(float);
        weight.qtype          = QType::NVFP4;
        weight.layout         = QuantLayout::BatchedBlockScaleK16M128x4;
        weight.group_size     = 16;
        weight.matrices       = 1;
        weight.rows           = rows;
        weight.columns        = columns;
        weight.codes          = codes.data();
        weight.scales         = scales.data();
        weight.divisors       = &divisor;
        return weight;
    }
};

struct ExpertFixture {
    MatrixFixture gate, up, down;

    [[nodiscard]] CpuExpertWeights weights() const {
        return {gate.view(), up.view(), down.view()};
    }
};

MatrixFixture make_matrix(int rows, int columns, Rng& rng, std::uint32_t seed, bool boundary) {
    MatrixFixture matrix;
    matrix.rows    = rows;
    matrix.columns = columns;
    matrix.codes.resize(static_cast<std::size_t>(rows) * columns / 2U);
    matrix.scales.resize(static_cast<std::size_t>(rows) * columns / 16U);

    constexpr std::uint8_t kCodes[] = {0x00, 0x01, 0x07, 0x08, 0x0f, 0x10, 0x38, 0x7f, 0x80, 0xff};
    for (std::size_t i = 0; i < matrix.codes.size(); ++i) {
        matrix.codes[i] = boundary ? kCodes[(i + seed) % std::size(kCodes)]
                                   : static_cast<std::uint8_t>(rng.next() & 0xffU);
    }

    constexpr std::uint8_t kScales[] = {0x28, 0x2c, 0x30, 0x34, 0x38, 0x3c, 0x40,
                                        0xa8, 0xac, 0xb0, 0xb4, 0xb8};
    constexpr std::uint8_t kBoundaryScales[] = {0x00, 0x01, 0x07, 0x08, 0x0f, 0x70,
                                                0x7e, 0x80, 0x81, 0x87, 0xf0, 0xfe};
    const std::size_t groups = static_cast<std::size_t>(columns / 16);
    for (int row = 0; row < rows; ++row) {
        for (std::size_t group = 0; group < groups; ++group) {
            const std::size_t offset = oracle_scale_offset(row, static_cast<int>(group), columns);
            if (offset >= matrix.scales.size()) {
                throw std::logic_error("oracle fixture: scale offset outside the plane");
            }
            matrix.scales[offset] =
                boundary ? kBoundaryScales[(static_cast<std::size_t>(row) * groups + group + seed) %
                                           std::size(kBoundaryScales)]
                         : kScales[rng.below(static_cast<std::uint32_t>(std::size(kScales)))];
        }
    }

    constexpr float kDivisors[] = {1.0F, 2.0F, 0.5F, 3.75F, 7.25F};
    matrix.divisor = boundary ? 0.25F : kDivisors[seed % std::size(kDivisors)];
    return matrix;
}

ExpertFixture make_expert(std::uint64_t seed, bool boundary) {
    Rng rng(seed);
    const std::uint32_t salt = static_cast<std::uint32_t>(seed & 0xffffffffU);
    return {make_matrix(kWidth, kHidden, rng, salt, boundary),
            make_matrix(kWidth, kHidden, rng, salt + 1U, boundary),
            make_matrix(kHidden, kWidth, rng, salt + 2U, boundary)};
}

std::vector<std::uint16_t> make_tokens(int tokens, Rng rng, bool boundary) {
    constexpr std::uint16_t kBoundary[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x3f80, 0xbf80,
                                           0x4000, 0xc000, 0x3e00, 0xbe00, 0x4110, 0xc110};
    std::vector<std::uint16_t> x(static_cast<std::size_t>(tokens) * kHidden);
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (boundary) {
            x[i] = kBoundary[(i + rng.below(4U)) % std::size(kBoundary)];
        } else {
            const float value = static_cast<float>(rng.next() >> 11) * (4.0F / 2097152.0F) - 2.0F;
            x[i] = bf16_from_float(value);
        }
    }
    return x;
}

void oracle_project(const MatrixFixture& matrix, const std::vector<double>& x, int tokens,
                    std::vector<double>& output) {
    const int rows = matrix.rows, columns = matrix.columns, groups = columns / 16;
    output.assign(static_cast<std::size_t>(tokens) * rows, 0.0);
    for (int row = 0; row < rows; ++row) {
        for (int group = 0; group < groups; ++group) {
            const double scale =
                oracle_e4m3fn(matrix.scales[oracle_scale_offset(row, group, columns)]) /
                static_cast<double>(matrix.divisor);
            const std::size_t code_begin =
                static_cast<std::size_t>(row) * (columns / 2U) + static_cast<std::size_t>(group) * 8U;
            for (int byte = 0; byte < 8; ++byte) {
                const double low = oracle_e2m1(matrix.codes[code_begin + byte]) * scale;
                const double high = oracle_e2m1(matrix.codes[code_begin + byte] >> 4) * scale;
                const std::size_t column = static_cast<std::size_t>(16 * group + 2 * byte);
                for (int t = 0; t < tokens; ++t) {
                    const std::size_t at = static_cast<std::size_t>(t) * rows + row;
                    output[at] += low * x[static_cast<std::size_t>(t) * columns + column];
                    output[at] += high * x[static_cast<std::size_t>(t) * columns + column + 1];
                }
            }
        }
    }
}

void oracle_expert(const ExpertFixture& fixture, const std::vector<std::uint16_t>& bits, int tokens,
                   std::vector<double>& reference) {
    std::vector<double> x(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) { x[i] = oracle_bf16(bits[i]); }

    std::vector<double> gate_out, up_out, middle;
    oracle_project(fixture.gate, x, tokens, gate_out);
    oracle_project(fixture.up, x, tokens, up_out);
    middle.resize(static_cast<std::size_t>(tokens) * kWidth);
    for (std::size_t i = 0; i < middle.size(); ++i) {
        middle[i] = gate_out[i] / (1.0 + std::exp(-gate_out[i])) * up_out[i];
    }
    oracle_project(fixture.down, middle, tokens, reference);
}

int compare(const std::string& name, const ExpertFixture& fixture,
            const std::vector<std::uint16_t>& x, CpuExpertWorkspace& workspace,
            std::vector<float>& output) {
    const int tokens = static_cast<int>(x.size() / kHidden);
    const auto weights = fixture.weights();
    std::atomic<bool> cancelled{false};
    std::vector<double> reference;
    oracle_expert(fixture, x, tokens, reference);

    int failures = 0;
    std::vector<CpuExpertBackend> backends{CpuExpertBackend::Scalar, CpuExpertBackend::Automatic};
    if (cpu_expert_backend_available(CpuExpertBackend::Avx2)) {
        backends.push_back(CpuExpertBackend::Avx2);
    }
    for (const CpuExpertBackend backend : backends) {
        std::fill(output.begin(), output.end(), 0.0F);
        moe_expert_cpu(x, weights, workspace, output, backend, &cancelled);
        const std::vector<double> actual(output.begin(), output.end());
        const auto stats = ninfer::test::compute_reduction_stats(
            actual.data(), reference.data(), static_cast<std::int64_t>(output.size()));
        g_worst_relative_l2 = std::max(g_worst_relative_l2, stats.relative_l2);
        if (!ninfer::test::reduction_passes(stats, static_cast<std::int64_t>(output.size()),
                                            kCriterion)) {
            std::cerr << name << " backend "
                      << cpu_expert_backend_name(backend) << ": relative L2 "
                      << stats.relative_l2 << ", max abs " << stats.maximum_absolute_error
                      << " at " << stats.maximum_error_index << '\n';
            ++failures;
        }
    }
    return failures;
}

template <class F>
int expect_throw(const std::string& name, F&& call) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        return 0;
    } catch (...) {
        std::cerr << name << ": wrong exception type\n";
        return 1;
    }
    std::cerr << name << ": expected std::invalid_argument\n";
    return 1;
}

template <class F>
int expect_cancelled(const std::string& name, F&& call) {
    try {
        call();
    } catch (const CpuExpertCancelled&) {
        return 0;
    } catch (...) {
        std::cerr << name << ": wrong exception type\n";
        return 1;
    }
    std::cerr << name << ": expected CpuExpertCancelled\n";
    return 1;
}

int check_contract() {
    int failures = 0;
    failures += expect_throw("workspace(0)", [] { CpuExpertWorkspace workspace(0); });
    failures += expect_throw("workspace(65536)", [] { CpuExpertWorkspace workspace(65536); });

    if (!cpu_expert_backend_available(CpuExpertBackend::Automatic) ||
        !cpu_expert_backend_available(CpuExpertBackend::Scalar) ||
        cpu_expert_backend_available(CpuExpertBackend::Avx512Vnni)) {
        std::cerr << "backend availability is inconsistent\n";
        ++failures;
    }
    if (std::strcmp(cpu_expert_backend_name(CpuExpertBackend::Automatic), "scalar") != 0 ||
        std::strcmp(cpu_expert_backend_name(CpuExpertBackend::Avx512Vnni), "avx512-vnni") != 0) {
        std::cerr << "backend name mismatch\n";
        ++failures;
    }

    const auto fixture = make_expert(91, false);
    const auto weights = fixture.weights();
    CpuExpertWorkspace workspace(1);
    const auto x = make_tokens(1, Rng(3), false);
    std::vector<float> y(static_cast<std::size_t>(kHidden));

    failures += expect_throw("empty input", [&] {
        moe_expert_cpu({}, weights, workspace, y);
    });
    failures += expect_throw("ragged input", [&] {
        const std::vector<std::uint16_t> ragged(kHidden + 1, 0);
        moe_expert_cpu(ragged, weights, workspace, y);
    });
    failures += expect_throw("output size", [&] {
        std::vector<float> short_y(kHidden - 1);
        moe_expert_cpu(x, weights, workspace, short_y);
    });
    failures += expect_throw("capacity", [&] {
        const auto two = make_tokens(2, Rng(4), false);
        std::vector<float> two_y(2U * kHidden);
        moe_expert_cpu(two, weights, workspace, two_y);
    });
    failures += expect_throw("unavailable backend", [&] {
        moe_expert_cpu(x, weights, workspace, y, CpuExpertBackend::Avx512Vnni);
    });
    failures += expect_cancelled("cancelled flag", [&] {
        std::atomic<bool> cancelled{true};
        moe_expert_cpu(x, weights, workspace, y, CpuExpertBackend::Scalar, &cancelled);
    });

    auto bad = weights;
    bad.gate.codes = nullptr;
    failures += expect_throw("null codes", [&] { moe_expert_cpu(x, bad, workspace, y); });
    bad = weights;
    bad.up.rows = kHidden;
    failures += expect_throw("wrong rows", [&] { moe_expert_cpu(x, bad, workspace, y); });
    bad = weights;
    bad.down.divisors = nullptr;
    failures += expect_throw("null divisor", [&] { moe_expert_cpu(x, bad, workspace, y); });
    bad = weights;
    bad.gate.qtype = QType::BF16_CTRL;
    failures += expect_throw("wrong qtype", [&] { moe_expert_cpu(x, bad, workspace, y); });
    bad = weights;
    bad.gate.matrices = 2;
    failures += expect_throw("wrong matrix count", [&] { moe_expert_cpu(x, bad, workspace, y); });

    float zero_divisor = 0.0F;
    bad = weights;
    bad.gate.divisors = &zero_divisor;
    failures += expect_throw("zero divisor", [&] { moe_expert_cpu(x, bad, workspace, y); });

    return failures;
}

} // namespace

int main() {
    int failures = 0;
    for (const std::uint64_t seed : {11ULL, 29ULL}) {
        const auto fixture = make_expert(seed, false);
        CpuExpertWorkspace workspace(8);
        Rng rng(seed ^ 0x5bf03635ULL);
        for (int tokens = 1; tokens <= 8; ++tokens) {
            const auto x = make_tokens(tokens, rng, false);
            std::vector<float> output(static_cast<std::size_t>(tokens) * kHidden);
            failures += compare("seed " + std::to_string(seed) + " T=" + std::to_string(tokens),
                                fixture, x, workspace, output);
        }
    }

    const auto boundary = make_expert(47, true);
    CpuExpertWorkspace boundary_workspace(8);
    for (const int tokens : {1, 8}) {
        const auto x = make_tokens(tokens, Rng(97), true);
        std::vector<float> output(static_cast<std::size_t>(tokens) * kHidden);
        failures += compare("boundary T=" + std::to_string(tokens), boundary, x,
                            boundary_workspace, output);
    }

    const auto repeat_fixture = make_expert(13, false);
    const auto repeat_x = make_tokens(3, Rng(131), false);
    CpuExpertWorkspace repeat_workspace(3);
    std::vector<float> first(3U * kHidden), second(3U * kHidden);
    const auto repeat_weights = repeat_fixture.weights();
    moe_expert_cpu(repeat_x, repeat_weights, repeat_workspace, first, CpuExpertBackend::Automatic);
    moe_expert_cpu(repeat_x, repeat_weights, repeat_workspace, second, CpuExpertBackend::Automatic);
    if (std::memcmp(first.data(), second.data(), first.size() * sizeof(float)) != 0) {
        std::cerr << "repeatability: Fixed operands produce different bytes\n";
        ++failures;
    }
    if (cpu_expert_backend_available(CpuExpertBackend::Avx2)) {
        moe_expert_cpu(repeat_x, repeat_weights, repeat_workspace, second,
                       CpuExpertBackend::Avx2);
        if (std::memcmp(first.data(), second.data(), first.size() * sizeof(float)) != 0) {
            std::cerr << "repeatability: Automatic is not the selected Avx2 backend\n";
            ++failures;
        }
    }

    failures += check_contract();

    std::cout << "moe_expert_cpu oracle: worst relative L2 " << g_worst_relative_l2 << '\n';
    if (failures != 0) {
        std::cerr << failures << " CPU expert oracle checks failed\n";
        return 1;
    }
    return 0;
}
