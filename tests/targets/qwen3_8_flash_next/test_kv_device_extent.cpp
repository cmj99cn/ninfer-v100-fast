// Host-only: the KV device-extent guard is a pure function with no CUDA/artifact dependency.
// It proves the M2 Task 3 acceptance error is actually executed: a device extent below the logical
// Main KV capacity must throw the explicit "not enabled yet" message before any allocation.

#include "targets/qwen4_exp/impl/runtime/kv_device_extent.h"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

} // namespace

int main() {
    using ninfer::targets::qwen4_exp::detail::kv_device_page_count;

    int failures = 0;

    constexpr std::uint32_t kPageTokens = 64;
    constexpr std::uint32_t kTokens     = 262144; // 4096 logical page groups
    constexpr std::uint32_t kLogicalGroups = kTokens / kPageTokens;

    failures += check(kv_device_page_count(kTokens, kPageTokens, 0) == kLogicalGroups + 1,
                      "default device extent did not match the logical page count");
    failures += check(kv_device_page_count(kTokens, kPageTokens, kLogicalGroups) ==
                          kLogicalGroups + 1,
                      "device extent equal to logical was rejected");

    bool below_rejected = false;
    std::string message;
    try {
        (void)kv_device_page_count(kTokens, kPageTokens, 1024);
    } catch (const std::invalid_argument& error) {
        below_rejected = true;
        message        = error.what();
    }
    failures += check(below_rejected &&
                          message == "KV host tier paging is not enabled yet",
                      "device extent below the logical capacity did not reach the explicit "
                      "not-enabled-yet error");

    bool above_rejected = false;
    try {
        (void)kv_device_page_count(kTokens, kPageTokens, kLogicalGroups + 1);
    } catch (const std::invalid_argument& error) {
        above_rejected =
            std::string(error.what()) == "KV host tier paging is not enabled yet";
    }
    failures += check(above_rejected,
                      "device extent above the logical capacity did not reach the explicit "
                      "not-enabled-yet error");

    bool zero_page_tokens_rejected = false;
    try {
        (void)kv_device_page_count(kTokens, 0, 0);
    } catch (const std::invalid_argument&) { zero_page_tokens_rejected = true; }
    failures += check(zero_page_tokens_rejected, "zero page token count was accepted");

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
