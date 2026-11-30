#include "targets/qwen3_8_flash_next/impl/load/page_cache_prewarm.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <sys/sysinfo.h>

namespace ninfer::targets::qwen3_8_flash_next::detail {

PrewarmPlan make_prewarm_plan(std::uint64_t mem_available_bytes, std::uint64_t reserve_bytes,
                              std::uint64_t total_pairs, std::uint64_t pair_bytes) noexcept {
    PrewarmPlan plan;
    plan.mem_available_bytes = mem_available_bytes;
    plan.reserve_bytes       = reserve_bytes;
    plan.total_pairs         = total_pairs;
    plan.pair_bytes          = pair_bytes;
    plan.budget_bytes =
        mem_available_bytes > reserve_bytes ? mem_available_bytes - reserve_bytes : 0;
    if (pair_bytes != 0) {
        const std::uint64_t by_budget = plan.budget_bytes / pair_bytes;
        plan.prewarm_pairs = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(by_budget, total_pairs));
    }
    return plan;
}

PrewarmPlan make_prewarm_plan(std::uint64_t reserve_bytes, std::uint64_t total_pairs,
                              std::uint64_t pair_bytes) {
    std::uint64_t available = 0;
    std::ifstream input("/proc/meminfo");
    std::string line;
    while (std::getline(input, line)) {
        if (line.rfind("MemAvailable:", 0) != 0) { continue; }
        std::istringstream fields(line.substr(13));
        std::uint64_t kilobytes = 0;
        if (fields >> kilobytes) { available = kilobytes * 1024ULL; }
        break;
    }
    if (available == 0) {
        struct sysinfo info {};
        if (::sysinfo(&info) == 0) {
            available = static_cast<std::uint64_t>(info.freeram) *
                        static_cast<std::uint64_t>(info.mem_unit);
        }
    }
    return make_prewarm_plan(available, reserve_bytes, total_pairs, pair_bytes);
}

std::vector<std::uint32_t> build_prewarm_order(std::span<const std::uint64_t> flat_counts,
                                               std::uint32_t rank_experts, bool use_profile) {
    const std::uint32_t count = static_cast<std::uint32_t>(flat_counts.size());
    std::vector<std::uint32_t> order(count);
    std::iota(order.begin(), order.end(), 0U);
    if (use_profile && rank_experts != 0) {
        std::stable_sort(order.begin(), order.end(), [&](std::uint32_t left, std::uint32_t right) {
            return flat_counts[left] > flat_counts[right];
        });
    }
    return order;
}

PageCachePrewarmer::PageCachePrewarmer(HostPairSource& source, std::uint32_t expert_begin,
                                       PrewarmPlan plan, std::vector<std::uint32_t> order)
    : source_(source), expert_begin_(expert_begin), plan_(plan), order_(std::move(order)),
      scratch_(static_cast<std::size_t>(plan.pair_bytes)) {
    worker_ = std::thread([this] { run(); });
}

PageCachePrewarmer::~PageCachePrewarmer() {
    stop();
    wait();
}

void PageCachePrewarmer::wait() noexcept {
    if (worker_.joinable()) { worker_.join(); }
}

void PageCachePrewarmer::run() {
    const auto start = std::chrono::steady_clock::now();
    if (plan_.pair_bytes != 0 && !scratch_.empty()) {
        const std::uint32_t rank_experts =
            static_cast<std::uint32_t>(kRankExperts);
        const std::uint32_t limit = std::min<std::uint32_t>(plan_.prewarm_pairs,
                                                            static_cast<std::uint32_t>(order_.size()));
        for (std::uint32_t index = 0; index < limit; ++index) {
            if (stop_.load(std::memory_order_acquire)) { break; }
            const std::uint32_t pair = order_[index];
            const std::uint32_t layer  = pair / rank_experts;
            const std::uint32_t expert = pair % rank_experts;
            const std::uint64_t before = source_.reads_started();
            try {
                source_.read(layer, expert_begin_ + expert, scratch_);
            } catch (...) {
                break;
            }
            completed_.store(index + 1, std::memory_order_relaxed);
            // Reads beyond this worker's own one belong to inference on this rank: back off so
            // prefill and decode keep the artifact bandwidth. Each rank owns its HostPairSource,
            // so the other rank's worker is invisible here.
            const bool foreground_active = source_.reads_started() - before > 1;
            std::this_thread::sleep_for(foreground_active ? std::chrono::milliseconds(5)
                                                          : std::chrono::microseconds(200));
        }
    }
    const auto elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    elapsed_ms_.store(elapsed, std::memory_order_relaxed);
    done_.store(true, std::memory_order_release);
    std::fprintf(stderr,
                 "[expert-prewarm] budget_bytes=%llu reserve_bytes=%llu prewarm_pairs=%u "
                 "completed=%u bytes=%llu elapsed_ms=%.1f\n",
                 static_cast<unsigned long long>(plan_.budget_bytes),
                 static_cast<unsigned long long>(plan_.reserve_bytes),
                 plan_.prewarm_pairs, completed_.load(std::memory_order_relaxed),
                 static_cast<unsigned long long>(completed_.load(std::memory_order_relaxed)) *
                     plan_.pair_bytes,
                 elapsed);
}

} // namespace ninfer::targets::qwen3_8_flash_next::detail
