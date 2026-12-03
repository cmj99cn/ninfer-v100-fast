#pragma once

#include <cstdint>
#include <stdexcept>

namespace ninfer::targets::qwen4_exp::detail {

// Logical and device-resident Main KV page counts for one rank's QSA cache.
//
// `logical_pages` is the historical `floor(kv_capacity_tokens / page_tokens) + 1` count (the
// trailing QSA page). `device_pages` is the number of physical K/V page slots. When the caller does
// not split the device extent (`device_page_groups == 0`) or the split is disabled
// (`device_page_groups == logical_page_groups`), both are the logical count and the device-only path
// is byte-identical to the historical layout. Otherwise the device slots are the requested
// `device_page_groups` and the remaining logical pages live in the pinned host tier.
struct KvPageExtent {
    std::uint32_t logical_pages = 0;
    std::uint32_t device_pages  = 0;
    [[nodiscard]] bool host_tier_active() const noexcept { return device_pages < logical_pages; }
};

[[nodiscard]] inline KvPageExtent kv_page_extent(std::uint32_t kv_capacity_tokens,
                                                 std::uint32_t page_tokens,
                                                 std::uint32_t device_page_groups) {
    if (page_tokens == 0) { throw std::invalid_argument("KV page token count must be positive"); }
    const std::uint32_t logical_page_groups = kv_capacity_tokens / page_tokens;
    const std::uint32_t logical_pages        = logical_page_groups + 1;
    if (device_page_groups == 0 || device_page_groups == logical_page_groups) {
        return KvPageExtent{logical_pages, logical_pages};
    }
    if (device_page_groups > logical_page_groups) {
        throw std::invalid_argument("KV resident page groups exceed the logical page groups");
    }
    return KvPageExtent{logical_pages, device_page_groups};
}

} // namespace ninfer::targets::qwen4_exp::detail
