// Host-only: the KV page-extent helper is a pure function with no CUDA/artifact dependency.
// It proves the historical logical extent (and its single trailing page) is preserved, and that an
// activated host tier keeps the logical page count while shrinking only the device slots.

#include "targets/qwen4_exp/impl/runtime/kv_device_extent.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

} // namespace

int main() {
    using ninfer::targets::qwen4_exp::detail::kv_page_extent;
    using ninfer::targets::qwen4_exp::detail::KvPageExtent;

    int failures = 0;

    constexpr std::uint32_t kPageTokens    = 64;
    constexpr std::uint32_t kTokens        = 262144; // 4096 logical page groups
    constexpr std::uint32_t kLogicalGroups = kTokens / kPageTokens;

    const KvPageExtent defaulted = kv_page_extent(kTokens, kPageTokens, 0);
    failures += check(defaulted.logical_pages == kLogicalGroups + 1 &&
                          defaulted.device_pages == kLogicalGroups + 1 &&
                          !defaulted.host_tier_active(),
                      "default extent did not match the historical logical page count");

    const KvPageExtent equal = kv_page_extent(kTokens, kPageTokens, kLogicalGroups);
    failures += check(equal.logical_pages == kLogicalGroups + 1 &&
                          equal.device_pages == kLogicalGroups + 1 && !equal.host_tier_active(),
                      "device extent equal to logical did not use the device-only path");

    const KvPageExtent paged = kv_page_extent(kTokens, kPageTokens, 1024);
    failures += check(paged.logical_pages == kLogicalGroups + 1 && paged.device_pages == 1024 &&
                          paged.host_tier_active(),
                      "active host tier did not keep the logical extent and shrink the device slots");

    bool above_rejected = false;
    try {
        (void)kv_page_extent(kTokens, kPageTokens, kLogicalGroups + 1);
    } catch (const std::invalid_argument&) { above_rejected = true; }
    failures += check(above_rejected, "device extent above the logical capacity was accepted");

    bool zero_page_tokens_rejected = false;
    try {
        (void)kv_page_extent(kTokens, 0, 0);
    } catch (const std::invalid_argument&) { zero_page_tokens_rejected = true; }
    failures += check(zero_page_tokens_rejected, "zero page token count was accepted");

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
