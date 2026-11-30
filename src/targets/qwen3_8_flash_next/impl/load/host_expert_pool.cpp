#include "targets/qwen3_8_flash_next/impl/load/host_expert_pool.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>

namespace ninfer::targets::qwen3_8_flash_next::detail {
namespace {

constexpr std::uint64_t kPairCodeBytes  = kPairCode;
constexpr std::uint64_t kPairScaleBytes = kPairScale;

struct Divisors {
    float gate = 0.0F, up = 0.0F, down = 0.0F;
};

} // namespace

namespace {
std::uint64_t prefetch_budget(std::uint64_t requested) {
    if (requested != 0) { return requested; }
    const char* value = std::getenv("NINFER_EXPERT_POOL_MIB");
    const double mib = value != nullptr ? std::strtod(value, nullptr) : 12288.0;
    return static_cast<std::uint64_t>(mib > 0.0 ? mib : 12288.0) * 1024ULL * 1024ULL;
}
} // namespace

HostExpertPool::HostExpertPool(HostPairSource& source, std::uint32_t expert_begin,
                                std::uint32_t loader_threads, std::uint64_t prefetch_bytes)
    : expert_begin_(expert_begin) {
    const std::uint64_t budget = prefetch_budget(prefetch_bytes);
    prefetch_pairs_ = static_cast<std::uint32_t>(
        std::max<std::uint64_t>(1, std::min<std::uint64_t>(kRankPairs, budget / kPairBytes)));
    bytes_ = static_cast<std::uint64_t>(kRankPairs) * kPairBytes;
    void* region = mmap(nullptr, static_cast<std::size_t>(bytes_), PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (region == MAP_FAILED) {
        base_  = nullptr;
        bytes_ = 0;
        return;
    }
    base_ = static_cast<std::byte*>(region);
    try {
        divisors_.resize(static_cast<std::size_t>(kRankPairs) * 3);
        present_.assign(static_cast<std::size_t>(kRankPairs), 0);
    } catch (...) {
        (void)munmap(base_, static_cast<std::size_t>(bytes_));
        base_  = nullptr;
        bytes_ = 0;
        return;
    }
    const std::uint32_t threads = std::max<std::uint32_t>(loader_threads, 1U);
    loaders_.reserve(threads);
    try {
        for (std::uint32_t index = 0; index < threads; ++index) {
            loaders_.emplace_back([this, &source] { load_worker(source); });
        }
    } catch (...) {
        next_.store(static_cast<std::uint32_t>(kRankPairs), std::memory_order_relaxed);
        for (std::thread& worker : loaders_) {
            if (worker.joinable()) { worker.join(); }
        }
        loaders_.clear();
        (void)munmap(base_, static_cast<std::size_t>(bytes_));
        base_  = nullptr;
        bytes_ = 0;
    }
}

HostExpertPool::~HostExpertPool() {
    next_.store(static_cast<std::uint32_t>(kRankPairs), std::memory_order_relaxed);
    for (std::thread& worker : loaders_) {
        if (worker.joinable()) { worker.join(); }
    }
    if (base_ != nullptr) { (void)munmap(base_, static_cast<std::size_t>(bytes_)); }
}

void HostExpertPool::load_worker(HostPairSource& source) {
    const auto total = prefetch_pairs_;
    for (;;) {
        const std::uint32_t index = next_.fetch_add(1, std::memory_order_relaxed);
        if (index >= total) { break; }
        const std::uint32_t layer  = index / static_cast<std::uint32_t>(kRankExperts);
        const std::uint32_t expert = index % static_cast<std::uint32_t>(kRankExperts);
        try {
            source.read(layer, expert_begin_ + expert,
                        std::span<std::byte>(base_ + static_cast<std::size_t>(index) * kPairBytes,
                                             static_cast<std::size_t>(kPairBytes)));
            float values[3]{};
            source.read_divisors(layer, expert_begin_ + expert, values);
            std::memcpy(divisors_.data() + static_cast<std::size_t>(index) * 3, values,
                        sizeof(values));
            present_[index] = 1;
            loaded_.fetch_add(1, std::memory_order_relaxed);
        } catch (...) {
            return;
        }
    }
    if (loaded_.load(std::memory_order_relaxed) == total) {
        ready_.store(true, std::memory_order_release);
    }
}

bool HostExpertPool::ensure(std::uint32_t layer, std::uint32_t expert, HostPairSource& source) noexcept {
    if (!available() || layer >= kTextLayers || expert >= kRankExperts) { return false; }
    const std::uint32_t index = layer * static_cast<std::uint32_t>(kRankExperts) + expert;
    if (present_[index]) { return true; }
    try {
        source.read(layer, expert_begin_ + expert,
                    std::span<std::byte>(base_ + static_cast<std::size_t>(index) * kPairBytes,
                                         static_cast<std::size_t>(kPairBytes)));
        float values[3]{};
        source.read_divisors(layer, expert_begin_ + expert, values);
        std::memcpy(divisors_.data() + static_cast<std::size_t>(index) * 3, values, sizeof(values));
        present_[index] = 1;
        return true;
    } catch (...) {
        return false;
    }
}

const std::byte* HostExpertPool::data(std::uint32_t layer, std::uint32_t expert) const noexcept {
    if (!available() || layer >= kTextLayers || expert >= kRankExperts) { return nullptr; }
    const std::uint32_t index =
        layer * static_cast<std::uint32_t>(kRankExperts) + expert;
    return base_ + static_cast<std::size_t>(index) * kPairBytes;
}

bool HostExpertPool::present(std::uint32_t layer, std::uint32_t expert) const noexcept {
    if (!available() || layer >= kTextLayers || expert >= kRankExperts) { return false; }
    const std::uint32_t index =
        layer * static_cast<std::uint32_t>(kRankExperts) + expert;
    return present_[static_cast<std::size_t>(index)] != 0;
}

const float* HostExpertPool::divisors(std::uint32_t layer, std::uint32_t expert) const noexcept {
    if (!available() || layer >= kTextLayers || expert >= kRankExperts) { return nullptr; }
    const std::uint32_t index =
        layer * static_cast<std::uint32_t>(kRankExperts) + expert;
    return divisors_.data() + static_cast<std::size_t>(index) * 3;
}

ops::CpuExpertWeights HostExpertPool::weights(std::uint32_t layer,
                                              std::uint32_t expert) const noexcept {
    const std::byte* pair = data(layer, expert);
    if (pair == nullptr) { return {}; }
    const std::uint32_t index = layer * static_cast<std::uint32_t>(kRankExperts) + expert;
    const float* divisor = divisors_.data() + static_cast<std::size_t>(index) * 3;
    ops::CpuExpertWeights result{};
    auto make = [&](const std::byte* codes, const std::byte* scales, const float* div,
                    int rows, int columns) {
        ninfer::BatchedNvfp4Weight w{};
        w.payload         = codes;
        w.payload_bytes   = static_cast<std::size_t>(rows) * columns;
        w.qtype           = QType::NVFP4;
        w.layout          = QuantLayout::BatchedBlockScaleK16M128x4;
        w.group_size      = 16;
        w.matrices        = 1;
        w.rows            = rows;
        w.columns         = columns;
        w.codes           = codes;
        w.scales          = scales;
        w.divisors        = div;
        return w;
    };
    result.gate = make(pair, pair + kPairCodeBytes, divisor, 640, 2560);
    result.up   = make(pair + kPairCodeBytes + kPairScaleBytes,
                       pair + 2 * kPairCodeBytes + kPairScaleBytes, divisor + 1, 640, 2560);
    result.down = make(pair + 2 * (kPairCodeBytes + kPairScaleBytes),
                       pair + 3 * kPairCodeBytes + 2 * kPairScaleBytes, divisor + 2, 2560, 640);
    return result;
}

} // namespace ninfer::targets::qwen3_8_flash_next::detail
