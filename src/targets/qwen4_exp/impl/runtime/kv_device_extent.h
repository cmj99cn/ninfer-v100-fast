#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::targets::qwen4_exp::detail {

// Device-extent guard for the KV host-tier staging step (M2 Task 3). The logical extent is the
// historical `floor(kv_capacity_tokens / page_tokens) + 1` page count (the trailing QSA page).
// A device page-group extent distinct from the logical one is rejected until host-tier paging is
// activated. TextState calls this while initializing `pages_`, which is declared before every KV
// plane and pinned-host buffer, so no KV/host allocation has happened when it throws.
[[nodiscard]] inline std::size_t kv_device_page_count(std::uint32_t kv_capacity_tokens,
                                                      std::uint32_t page_tokens,
                                                      std::uint32_t device_page_groups) {
    if (page_tokens == 0) { throw std::invalid_argument("KV page token count must be positive"); }
    const std::uint32_t logical_page_groups = kv_capacity_tokens / page_tokens;
    const std::uint32_t resolved_page_groups =
        device_page_groups == 0 ? logical_page_groups : device_page_groups;
    if (resolved_page_groups != logical_page_groups) {
        throw std::invalid_argument("KV host tier paging is not enabled yet");
    }
    return static_cast<std::size_t>(resolved_page_groups) + 1;
}

} // namespace ninfer::targets::qwen4_exp::detail
