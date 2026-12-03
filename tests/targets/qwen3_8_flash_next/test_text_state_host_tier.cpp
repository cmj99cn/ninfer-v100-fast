// GPU construction test for the active KV host tier on TextState, using the 4-layer harness shape
// (one QSA layer) without loading the full model or running any long-context forward.
//
// It proves the logical/device split, the per-QSA-layer page caches, the distinct token/index page
// tables, and that reset() clears every cache back to Unwritten with no pins or retained tail.

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "ninfer/ops/ple.h"
#include "ninfer/ops/qsa.h"
#include "targets/qwen3_8_flash_next/impl/variant.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <iostream>
#include <stdexcept>
#include <vector>

#define NINFER_QWEN4EXP_VARIANT ::ninfer::targets::qwen3_8_flash_next::detail::Variant
#define NINFER_QWEN4EXP_RUNTIME_NS flash_next_host_tier_test_runtime
#include "targets/qwen4_exp/impl/runtime/text_context.h"
#include "targets/qwen4_exp/impl/runtime/text_context_impl.h"

namespace {

namespace detail = ninfer::targets::qwen3_8_flash_next::detail;
namespace rt     = ninfer::targets::qwen4_exp::detail::flash_next_host_tier_test_runtime;
namespace qwen4_exp = ninfer::targets::qwen4_exp;
namespace ops     = ninfer::ops;

int failures = 0;

void check(bool condition, const char* message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

void fetch_stub(void*, const ops::PleRowAddress*, std::size_t, std::byte*) {}

int run(ninfer::DeviceContext& device) {
    std::array<float, ops::kPleShards> divisors{};
    detail::Variant::ModelView model{};
    model.loaded_layers     = 4; // one QSA layer (layer 3)
    model.ple.rows.context  = nullptr;
    model.ple.rows.fetch    = &fetch_stub;
    model.ple.rows.divisors = divisors.data();

    constexpr std::uint32_t kPageTokens = detail::Variant::kv_page_tokens;
    constexpr std::uint32_t kPrefill    = 64;
    const std::uint32_t maximum_groups =
        (detail::Variant::maximum_context + kPageTokens - 1U) / kPageTokens;
    // Smallest active split: the resident floor is min(selection, max groups) + chunk pages + 2,
    // and the logical plan must be one page group larger so the two extents differ.
    const std::uint32_t floor_groups =
        std::min<std::uint32_t>(ops::kQsaSelectionCapacity, maximum_groups) +
        (kPrefill + kPageTokens - 1U) / kPageTokens + 2U;
    const std::uint32_t main_groups     = floor_groups + 1U;
    const std::uint32_t capacity_tokens = main_groups * kPageTokens;
    const std::uint32_t logical_pages   = capacity_tokens / kPageTokens + 1U;

    rt::TextState state(device, model, capacity_tokens, kPrefill, /*tp=*/1, /*rank=*/0,
                        /*replay_width=*/1, floor_groups, /*host_mib=*/0);

    check(state.qsa_host_tier_active(), "the constructed state did not activate the host tier");
    check(state.qsa_cache_count() == 1, "the 4-layer harness should own exactly one QSA cache");
    check(state.qsa_page_cache(0) != nullptr, "QSA slot 0 has no page cache");
    check(state.qsa_page_cache(1) == nullptr, "QSA slot 1 should not exist in the 4-layer harness");

    const ops::QsaCacheView cache = state.cache(0);
    check(cache.k_pages.ne[3] == static_cast<std::int32_t>(floor_groups),
          "the token K plane is not sized to the device page extent");
    check(cache.v_pages.ne[3] == static_cast<std::int32_t>(floor_groups),
          "the token V plane is not sized to the device page extent");
    check(cache.index_k_pages.ne[3] == static_cast<std::int32_t>(logical_pages),
          "the index-K plane is not sized to the logical page extent");
    check(cache.token_page_table.ne[0] == static_cast<std::int32_t>(logical_pages) &&
              cache.token_page_table.ne[1] == 1,
          "the token page table is not logical x 1");
    check(cache.page_table.ne[0] == static_cast<std::int32_t>(logical_pages) &&
              cache.page_table.ne[1] == 1,
          "the index page table is not logical x 1");
    check(cache.token_page_table.data != cache.page_table.data,
          "the active token and index page tables must be distinct buffers");
    check(cache.k_pages.ne[3] < cache.index_k_pages.ne[3],
          "the device K/V extent should be smaller than the logical index extent");

    qwen4_exp::detail::QsaPageCache* page_cache = state.qsa_page_cache(0);
    check(page_cache->logical_pages() == logical_pages, "cache logical page count mismatch");
    check(page_cache->device_pages() == floor_groups, "cache device page count mismatch");
    check(state.qsa_host_bytes() > 0, "the active tier reports no pinned host bytes");
    check(state.qsa_spill_count() == 0 && state.qsa_restore_count() == 0,
          "a freshly reset host tier has non-zero spill/restore counters");
    check(state.qsa_lifetime_spill_count() == 0 && state.qsa_lifetime_restore_count() == 0,
          "a freshly constructed host tier has non-zero lifetime page counters");

    std::vector<std::int32_t> table(static_cast<std::size_t>(logical_pages));
    CUDA_CHECK(cudaMemcpy(table.data(), cache.token_page_table.data,
                          table.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost));
    check(std::all_of(table.begin(), table.end(), [](std::int32_t slot) { return slot == -1; }),
          "a freshly reset token table should map every page to -1");

    page_cache->pin(0);
    page_cache->retain_tail(0);
    state.reset();
    check(page_cache->pinned_tail() == -1, "reset did not clear the retained tail");
    check(page_cache->device_page_count() == 0, "reset did not free the device slots");
    check(state.qsa_spill_count() == 0 && state.qsa_restore_count() == 0,
          "reset did not clear the host-tier spill/restore counters");
    bool all_unwritten = true;
    bool any_pinned    = false;
    for (std::uint32_t page = 0; page < logical_pages; ++page) {
        all_unwritten = all_unwritten &&
                        page_cache->state(page) ==
                            qwen4_exp::detail::KvPageState::Unwritten;
        any_pinned = any_pinned || page_cache->pinned(page);
    }
    check(all_unwritten, "reset left a written page state behind");
    check(!any_pinned, "reset left a page pinned");
    return failures;
}

} // namespace

int main() {
    int count                   = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&count);
    if (count_err == cudaErrorNoDevice || count_err == cudaErrorInsufficientDriver ||
        (count_err == cudaSuccess && count == 0)) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    if (count_err != cudaSuccess) {
        std::cerr << "cudaGetDeviceCount failed: " << cudaGetErrorString(count_err) << '\n';
        return 1;
    }

    ninfer::DeviceContext device(0);
    int result = 0;
    try {
        result = run(device);
    } catch (const std::exception& error) {
        std::cerr << "unexpected exception: " << error.what() << '\n';
        result = 1;
    }
    return result == 0 ? 0 : 1;
}
