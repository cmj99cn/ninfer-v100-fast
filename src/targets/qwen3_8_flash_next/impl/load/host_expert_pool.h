#pragma once

#include "core/tensor.h"
#include "ninfer/ops/moe_expert_cpu.h"
#include "targets/qwen3_8_flash_next/impl/load/expert_cache.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

namespace ninfer::targets::qwen3_8_flash_next::detail {

// Full, pageable host copy of this rank's (layer, expert) code/scale pairs. Different from
// HostExpertArena, this pool holds every pair so the CPU can compute a miss without moving its
// 2.7 MiB weight over PCIe. Loading starts in the constructor on background threads; `ready()`
// turns true once every pair and divisor has been read. If the reservation cannot be made the
// pool is unavailable and callers must fall back to the artifact source.
class HostExpertPool {
public:
    // `prefetch_bytes` bounds the pairs the background loaders materialize (0: the
    // NINFER_EXPERT_POOL_MIB environment, default 12 GiB per rank). The whole region is reserved
    // virtually; pairs outside the prefetch window are read on demand by ensure().
    HostExpertPool(HostPairSource& source, std::uint32_t expert_begin,
                    std::uint32_t loader_threads = 4, std::uint64_t prefetch_bytes = 0);
    ~HostExpertPool();

    HostExpertPool(const HostExpertPool&)            = delete;
    HostExpertPool& operator=(const HostExpertPool&) = delete;

    [[nodiscard]] bool available() const noexcept { return base_ != nullptr; }
    [[nodiscard]] bool ready() const noexcept { return ready_.load(std::memory_order_acquire); }
    [[nodiscard]] bool full() const noexcept { return prefetch_pairs_ >= kRankPairs; }
    // Blocks until the background loaders finish. The destructor joins them again harmlessly.
    void wait_ready() noexcept {
        for (std::thread& worker : loaders_) {
            if (worker.joinable()) { worker.join(); }
        }
    }
    [[nodiscard]] const std::byte* region() const noexcept { return base_; }
    [[nodiscard]] std::uint64_t bytes() const noexcept { return available() ? bytes_ : 0; }
    [[nodiscard]] std::uint32_t loaded() const noexcept {
        return loaded_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] const std::byte* data(std::uint32_t layer, std::uint32_t expert) const noexcept;
    // Read-only views of a slot's materialization state and its three divisors. Both are stored
    // verbatim from the artifact source, so an H2D pull and a divisor copy carry unchanged bytes.
    [[nodiscard]] bool present(std::uint32_t layer, std::uint32_t expert) const noexcept;
    [[nodiscard]] const float* divisors(std::uint32_t layer, std::uint32_t expert) const noexcept;
    // Materializes one pair if the background loaders have not reached it yet. The slot address is
    // stable, so ExpertDelivery's pinned pointers and GPU copies stay valid either way.
    bool ensure(std::uint32_t layer, std::uint32_t expert, HostPairSource& source) noexcept;
    [[nodiscard]] ops::CpuExpertWeights weights(std::uint32_t layer,
                                                 std::uint32_t expert) const noexcept;

private:
    void load_worker(HostPairSource& source);

    std::byte* base_        = nullptr;
    std::uint64_t bytes_    = 0;
    std::uint32_t expert_begin_ = 0;
    std::uint32_t prefetch_pairs_ = 0;
    std::vector<unsigned char> present_;
    std::vector<float> divisors_;
    std::atomic<std::uint32_t> next_{0};
    std::atomic<std::uint32_t> loaded_{0};
    std::atomic<bool> ready_{false};
    std::vector<std::thread> loaders_;
};

} // namespace ninfer::targets::qwen3_8_flash_next::detail
