// Budget arithmetic and hot-to-cold ordering for the background page-cache prewarmer. Host only:
// no artifact, device, or inference route is needed to verify the plan the worker executes.

#include "targets/qwen3_8_flash_next/impl/load/page_cache_prewarm.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <span>
#include <string>
#include <vector>

namespace cache = ninfer::targets::qwen3_8_flash_next::detail;

namespace {

int g_failures = 0;

void require(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++g_failures;
    }
}

constexpr std::uint64_t kGiB = 1ULL << 30;
constexpr std::uint64_t kPair = 2764800ULL;
constexpr std::uint64_t kTotal = 12288ULL;

void check_budget() {
    const auto capped = cache::make_prewarm_plan(100 * kGiB, 12 * kGiB, kTotal, kPair);
    require(capped.budget_bytes == 88 * kGiB, "budget is MemAvailable minus the reserve");
    require(capped.prewarm_pairs == kTotal, "a budget above the artifact heats every pair");

    const auto limited = cache::make_prewarm_plan(20 * kGiB, 12 * kGiB, kTotal, kPair);
    const std::uint64_t expected = (8 * kGiB) / kPair;
    require(limited.budget_bytes == 8 * kGiB, "the limited budget is the residual memory");
    require(limited.prewarm_pairs == expected, "the limited budget covers budget/pair_bytes pairs");
    require(limited.prewarm_pairs < kTotal, "the limited budget does not read the whole artifact");

    const auto zero = cache::make_prewarm_plan(10 * kGiB, 12 * kGiB, kTotal, kPair);
    require(zero.budget_bytes == 0 && zero.prewarm_pairs == 0,
            "a reserve at or above MemAvailable leaves no budget and no reads");

    const auto tiny = cache::make_prewarm_plan(12 * kGiB + kPair / 2, 12 * kGiB, kTotal, kPair);
    require(tiny.prewarm_pairs == 0, "a budget below one pair rounds down to zero reads");

    const auto host = cache::make_prewarm_plan(2 * kGiB, kTotal, kPair);
    require(host.mem_available_bytes > 0 && host.prewarm_pairs <= kTotal,
            "the /proc/meminfo path returns a plan bounded by the pair universe");
}

void check_order() {
    const std::uint32_t rank_experts = 4;
    const std::vector<std::uint64_t> counts{10, 50, 30, 50, 0, 7, 0, 30};

    const auto natural = cache::build_prewarm_order(counts, rank_experts, false);
    std::vector<std::uint32_t> sequence(natural.size());
    std::iota(sequence.begin(), sequence.end(), 0U);
    require(natural == sequence, "without a profile the natural layer/expert order is kept");

    const auto hot = cache::build_prewarm_order(counts, rank_experts, true);
    require(hot.size() == counts.size(), "the hot order covers every local pair exactly once");
    std::vector<bool> seen(counts.size(), false);
    for (std::uint32_t index : hot) {
        require(index < counts.size() && !seen[index], "a pair appears once in the hot order");
        seen[index] = true;
    }
    require(hot[0] == 1 && hot[1] == 3, "the highest counts come first with natural tie breaks");
    require(hot[2] == 2 && hot[3] == 7, "the next counts keep their natural tie order");
    require(hot[hot.size() - 2] == 4 && hot[hot.size() - 1] == 6,
            "pairs absent from the profile (zero count) are last");

    const std::vector<std::uint64_t> flat(8, 0);
    const auto cold = cache::build_prewarm_order(flat, rank_experts, true);
    require(cold == sequence, "an all-zero profile degrades to natural order");
}

} // namespace

int main() {
    check_budget();
    check_order();
    if (g_failures == 0) { std::cout << "prewarm plan: budget + order OK\n"; }
    return g_failures == 0 ? 0 : 1;
}
