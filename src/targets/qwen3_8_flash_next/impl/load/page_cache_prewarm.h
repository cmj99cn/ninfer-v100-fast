#pragma once

#include "targets/qwen3_8_flash_next/impl/load/expert_cache.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <thread>
#include <vector>

namespace ninfer::targets::qwen3_8_flash_next::detail {

// Result of the startup budget calculation. `budget_bytes` is MemAvailable minus the configured
// reserve; `prewarm_pairs` is min(budget_bytes / pair_bytes, total_pairs). The pair count is the
// only quantity the background reader acts on; no host allocation of that size is made.
struct PrewarmPlan {
    std::uint64_t mem_available_bytes = 0;
    std::uint64_t reserve_bytes       = 0;
    std::uint64_t budget_bytes        = 0;
    std::uint64_t total_pairs         = 0;
    std::uint64_t pair_bytes          = 0;
    std::uint32_t prewarm_pairs       = 0;
};

// Pure functions, independent of the artifact and the background worker. MemAvailable comes from
// /proc/meminfo (falling back to sysinfo) and is supplied by the caller so the arithmetic is
// directly testable. A zero/short budget yields zero pairs; a budget above the artifact yields all.
[[nodiscard]] PrewarmPlan make_prewarm_plan(std::uint64_t mem_available_bytes,
                                            std::uint64_t reserve_bytes,
                                            std::uint64_t total_pairs,
                                            std::uint64_t pair_bytes) noexcept;
[[nodiscard]] PrewarmPlan make_prewarm_plan(std::uint64_t reserve_bytes,
                                            std::uint64_t total_pairs,
                                            std::uint64_t pair_bytes);

// Returns local pair indices (layer * rank_experts + expert) in prewarm order. With a profile the
// hottest pairs come first (descending access count, natural index as tie break); pairs absent from
// the profile have count 0 and are last. Without one the natural layer/expert order is preserved.
[[nodiscard]] std::vector<std::uint32_t> build_prewarm_order(
    std::span<const std::uint64_t> flat_counts, std::uint32_t rank_experts, bool use_profile);

// Reads the first `plan.prewarm_pairs` pairs of `order` through the artifact's own mmap source so
// the OS page cache holds them. The worker starts in the constructor and is joined by wait() or
// the destructor; it never blocks the first inference request.
class PageCachePrewarmer {
public:
    PageCachePrewarmer(HostPairSource& source, std::uint32_t expert_begin, PrewarmPlan plan,
                       std::vector<std::uint32_t> order);
    ~PageCachePrewarmer();

    PageCachePrewarmer(const PageCachePrewarmer&)            = delete;
    PageCachePrewarmer& operator=(const PageCachePrewarmer&) = delete;

    void wait() noexcept;
    void stop() noexcept { stop_.store(true, std::memory_order_release); }
    [[nodiscard]] bool done() const noexcept { return done_.load(std::memory_order_acquire); }
    [[nodiscard]] std::uint32_t completed() const noexcept {
        return completed_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] double elapsed_ms() const noexcept { return elapsed_ms_.load(std::memory_order_relaxed); }
    [[nodiscard]] const PrewarmPlan& plan() const noexcept { return plan_; }

private:
    void run();

    HostPairSource& source_;
    std::uint32_t expert_begin_;
    PrewarmPlan plan_;
    std::vector<std::uint32_t> order_;
    std::vector<std::byte> scratch_;
    std::thread worker_;
    std::atomic<std::uint32_t> completed_{0};
    std::atomic<bool> done_{false};
    std::atomic<bool> stop_{false};
    std::atomic<double> elapsed_ms_{0.0};
};

} // namespace ninfer::targets::qwen3_8_flash_next::detail
