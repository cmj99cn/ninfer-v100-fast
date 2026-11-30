#include "targets/qwen3_8_flash_next/impl/load/nvfp4_expert_cpu_products.h"

#include "core/cpu_spin_pool.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ninfer::targets::qwen3_8_flash_next::detail {
namespace {

constexpr std::size_t kHidden  = static_cast<std::size_t>(TextConfig::hidden);
constexpr std::size_t kWidth   = static_cast<std::size_t>(TextConfig::expert_intermediate);
constexpr std::size_t kPairCodeBytes  = static_cast<std::size_t>(kPairCode);
constexpr std::size_t kPairScaleBytes = static_cast<std::size_t>(kPairScale);

} // namespace

ExpertDivisorTable read_expert_divisors(HostPairSource& source, std::uint32_t expert_begin) {
    ExpertDivisorTable table(static_cast<std::size_t>(kTextLayers) * kRankExperts * 3, 0.0F);
    for (std::uint32_t layer = 0; layer < kTextLayers; ++layer) {
        for (std::uint32_t expert = 0; expert < kRankExperts; ++expert) {
            float values[3]{};
            source.read_divisors(layer, expert_begin + expert, values);
            const std::size_t at =
                (static_cast<std::size_t>(layer) * kRankExperts + expert) * 3;
            std::memcpy(table.data() + at, values, sizeof(values));
        }
    }
    return table;
}

ops::CpuExpertWeights nvfp4_weights(const std::byte* pair, const float* divisors) noexcept {
    ops::CpuExpertWeights result{};
    if (pair == nullptr || divisors == nullptr) { return result; }
    auto make = [&](const std::byte* codes, const std::byte* scales, const float* divisor,
                    int rows, int columns) {
        BatchedNvfp4Weight w{};
        w.payload         = codes;
        w.payload_bytes   = static_cast<std::size_t>(rows) * columns / 2 +
                            static_cast<std::size_t>(rows) * columns / 16;
        w.qtype           = QType::NVFP4;
        w.layout          = QuantLayout::BatchedBlockScaleK16M128x4;
        w.group_size      = 16;
        w.matrices        = 1;
        w.rows            = rows;
        w.columns         = columns;
        w.codes           = codes;
        w.scales          = scales;
        w.divisors        = divisor;
        return w;
    };
    constexpr int kRows    = static_cast<int>(kWidth);
    constexpr int kDownRows = static_cast<int>(kHidden);
    constexpr int kColumns = static_cast<int>(kHidden);
    constexpr int kDownColumns = static_cast<int>(kWidth);
    result.gate = make(pair, pair + kPairCodeBytes, divisors, kRows, kColumns);
    result.up   = make(pair + kPairCodeBytes + kPairScaleBytes,
                       pair + 2 * kPairCodeBytes + kPairScaleBytes, divisors + 1, kRows, kColumns);
    result.down = make(pair + 2 * (kPairCodeBytes + kPairScaleBytes),
                       pair + 3 * kPairCodeBytes + 2 * kPairScaleBytes, divisors + 2,
                       kDownRows, kDownColumns);
    return result;
}

Nvfp4ExpertCpuProducts::Nvfp4ExpertCpuProducts(ExpertDivisorTable divisors,
                                                ops::CpuExpertBackend backend,
                                                std::uint32_t expert_begin)
    : divisors_(std::move(divisors)), backend_(backend), expert_begin_(expert_begin) {}

const float* Nvfp4ExpertCpuProducts::divisors_for(std::size_t layer,
                                                   std::int32_t expert) const {
    if (layer >= kTextLayers || expert < 0) {
        throw std::invalid_argument("nvfp4 expert CPU products: expert outside this rank");
    }
    std::uint32_t local = static_cast<std::uint32_t>(expert);
    if (local >= kRankExperts) {
        // A global id (rank 1: 256..511) addresses this rank's local row through its base.
        const std::int64_t mapped = static_cast<std::int64_t>(expert) -
                                    static_cast<std::int64_t>(expert_begin_);
        if (mapped < 0 || mapped >= static_cast<std::int64_t>(kRankExperts)) {
            throw std::invalid_argument("nvfp4 expert CPU products: expert outside this rank");
        }
        local = static_cast<std::uint32_t>(mapped);
    }
    const std::size_t at = (layer * kRankExperts + local) * 3;
    if (divisors_.size() < at + 3) {
        throw std::invalid_argument("nvfp4 expert CPU products: divisor table is short");
    }
    return divisors_.data() + at;
}

ExpertCpuProducts::Done Nvfp4ExpertCpuProducts::compute(const Work& work) {
    const auto started = std::chrono::steady_clock::now();
    const std::size_t pairs = work.ids.size();
    const auto elapsed = [&started] {
        return std::chrono::duration<double, std::micro>(
                   std::chrono::steady_clock::now() - started).count();
    };
    if (pairs == 0) { return {0, 0.0}; }
    if (work.inputs == nullptr || work.products == nullptr) {
        throw std::invalid_argument("nvfp4 expert CPU products: missing input or product buffer");
    }
    if (pairs > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("nvfp4 expert CPU products: too many pairs");
    }
    const auto* input = reinterpret_cast<const std::uint16_t*>(work.inputs);
    auto* output = reinterpret_cast<float*>(work.products);

    // One job per CPU expert: its pairs are disjoint from every other job's, so all jobs write
    // disjoint hidden rows of `products`. Each job has a private workspace and input staging;
    // a pool worker can claim two jobs with the same index modulo the thread count, so sharing
    // those buffers across jobs would overwrite a live activation.
    struct Job {
        std::vector<std::uint32_t> slots;
        std::vector<std::uint16_t> x;
        std::vector<float> y;
        ops::CpuExpertWorkspace workspace;
        ops::CpuExpertWeights weights;

        explicit Job(std::uint32_t count)
            : x(static_cast<std::size_t>(count) * kHidden),
              y(static_cast<std::size_t>(count) * kHidden), workspace(count) {}
    };
    std::vector<Job> jobs;
    jobs.reserve(work.experts.size());
    for (std::size_t i = 0; i < work.experts.size(); ++i) {
        std::vector<std::uint32_t> slots;
        for (std::size_t p = 0; p < pairs; ++p) {
            if (work.ids[p] == work.experts[i]) {
                slots.push_back(static_cast<std::uint32_t>(p));
            }
        }
        if (slots.empty()) { continue; }
        const auto& blobs = work.blobs[i];
        if (blobs.empty() || blobs.front() == nullptr) {
            throw std::invalid_argument("nvfp4 expert CPU products: missing host expert bytes");
        }
        jobs.emplace_back(static_cast<std::uint32_t>(slots.size()));
        Job& job = jobs.back();
        job.slots = std::move(slots);
        job.weights = nvfp4_weights(blobs.front(), divisors_for(work.layer, work.experts[i]));
        for (std::size_t s = 0; s < job.slots.size(); ++s) {
            const std::size_t row = single_input_ ? 0 : static_cast<std::size_t>(job.slots[s]);
            std::memcpy(job.x.data() + s * kHidden, input + row * kHidden,
                        kHidden * sizeof(std::uint16_t));
        }
    }
    if (jobs.empty()) {
        const double microseconds = elapsed();
        cpu_microseconds_.fetch_add(static_cast<std::uint64_t>(microseconds),
                                    std::memory_order_relaxed);
        return {std::size_t{0}, microseconds};
    }

    auto run = [&](std::size_t index) {
        Job& job = jobs[index];
        ops::moe_expert_cpu(job.x, job.weights, job.workspace, job.y, backend_);
        for (std::size_t s = 0; s < job.slots.size(); ++s) {
            std::memcpy(output + static_cast<std::size_t>(job.slots[s]) * kHidden,
                        job.y.data() + s * kHidden, kHidden * sizeof(float));
        }
    };
    if (work.pool != nullptr) {
        work.pool->run(jobs.size(), run);
    } else {
        for (std::size_t i = 0; i < jobs.size(); ++i) { run(i); }
    }
    const double microseconds = elapsed();
    cpu_microseconds_.fetch_add(static_cast<std::uint64_t>(microseconds),
                                std::memory_order_relaxed);
    return {pairs * kHidden * sizeof(float), microseconds};
}

void merge_cpu_products(std::span<const float> products, std::span<const std::int32_t> cpu,
                        std::span<const float> coefficients, std::span<float> total,
                        std::uint32_t tokens, std::uint32_t top_k) noexcept {
    const std::size_t entries = static_cast<std::size_t>(tokens) * top_k;
    if (products.size() < entries * kHidden || coefficients.size() < entries ||
        total.size() < static_cast<std::size_t>(tokens) * kHidden) {
        return;
    }
    for (std::size_t p = 0; p < entries; ++p) {
        if (cpu[p] == 0) { continue; }
        float* row = total.data() + (p / top_k) * kHidden;
        const float* contribution = products.data() + p * kHidden;
        const float coefficient = coefficients[p];
        for (std::size_t h = 0; h < kHidden; ++h) {
            row[h] += contribution[h] * coefficient;
        }
    }
}

void Nvfp4CpuDeliveryConfig::apply(ExpertDeliveryOptions& options,
                                   Nvfp4ExpertCpuProducts& products,
                                   std::uint32_t pair_capacity) const noexcept {
    options.cpu.products     = &products;
    options.cpu.input_bytes  = static_cast<std::size_t>(pair_capacity) * kHidden * sizeof(std::uint16_t);
    options.cpu.product_bytes = static_cast<std::size_t>(pair_capacity) * kHidden * sizeof(float);
    options.cpu.share        = fixed_share();
    options.cpu.balance      = balance();
    options.cpu.threads      = threads;
}

} // namespace ninfer::targets::qwen3_8_flash_next::detail
