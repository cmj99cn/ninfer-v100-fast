// Minimal-GPU INT8-G64 QSA cache test for TextState: full-device code+scale planes, the INT8 cache
// view, reset zeroing, per-profile byte accounting, the capacity curve split, and the construction
// rejection of speculative/prefix paths that still assume 2-byte logical KV planes.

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
#define NINFER_QWEN4EXP_RUNTIME_NS flash_next_int8_test_runtime
#include "targets/qwen4_exp/impl/runtime/layouts_impl.h"
#include "targets/qwen4_exp/impl/runtime/text_context.h"
#include "targets/qwen4_exp/impl/runtime/text_context_impl.h"

namespace {

namespace detail    = ninfer::targets::qwen3_8_flash_next::detail;
namespace rt        = ninfer::targets::qwen4_exp::detail::flash_next_int8_test_runtime;
namespace qwen4_exp = ninfer::targets::qwen4_exp;
namespace ops       = ninfer::ops;

int failures = 0;

void check(bool condition, const char* message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

void fetch_stub(void*, const ops::PleRowAddress*, std::size_t, std::byte*) {}

template <typename Exception, typename Fn>
void expect_throw(const char* message, Fn&& fn) {
    try {
        fn();
    } catch (const Exception&) {
        return;
    } catch (const std::exception& error) {
        ++failures;
        std::cerr << "FAIL: " << message << " threw the wrong type: " << error.what() << '\n';
        return;
    }
    ++failures;
    std::cerr << "FAIL: " << message << " did not throw\n";
}

detail::Variant::ModelView make_model(std::array<float, ops::kPleShards>& divisors,
                                      std::size_t loaded_layers = 4) {
    detail::Variant::ModelView model{};
    model.loaded_layers     = loaded_layers;
    model.ple.rows.context  = nullptr;
    model.ple.rows.fetch    = &fetch_stub;
    model.ple.rows.divisors = divisors.data();
    return model;
}

void write_plane(const ninfer::Tensor& plane, std::uint8_t pattern, cudaStream_t stream) {
    if (plane.bytes() == 0) { return; }
    CUDA_CHECK(cudaMemsetAsync(plane.data, pattern, plane.bytes(), stream));
}

bool plane_is_zero(const ninfer::Tensor& plane, cudaStream_t stream) {
    std::vector<std::uint8_t> bytes(plane.bytes());
    if (bytes.empty()) { return true; }
    CUDA_CHECK(cudaMemcpyAsync(bytes.data(), plane.data, bytes.size(), cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return std::all_of(bytes.begin(), bytes.end(), [](std::uint8_t v) { return v == 0; });
}

void check_int8_state(ninfer::DeviceContext& device,
                      detail::Variant::ModelView& model) {
    using ninfer::DType;
    using ninfer::KvCacheStorage;
    constexpr std::uint32_t kPageTokens = detail::Variant::kv_page_tokens;
    const std::uint32_t capacity_tokens = 8 * kPageTokens;
    const std::uint32_t pages = capacity_tokens / kPageTokens + 1;
    const std::int32_t heads = detail::TextConfig::kv_heads; // tp1 keeps both KV heads

    rt::TextState int8_state(device, model, capacity_tokens, /*forward_tokens=*/64, /*tp=*/1,
                             /*rank=*/0, /*replay_width=*/1, /*device_page_groups=*/0,
                             /*host_mib=*/0, KvCacheStorage::Int8Group64);
    check(int8_state.kv_cache() == KvCacheStorage::Int8Group64, "state did not select INT8 KV");
    check(!int8_state.qsa_host_tier_active(), "INT8 full-device state activated the host tier");

    const ops::QsaCacheView cache = int8_state.cache(0);
    check(cache.storage == ops::QsaKvStorage::Int8Group64, "INT8 cache view storage profile");
    check(cache.quant_group == 64, "INT8 cache view quant group");
    check(cache.k_pages.dtype == DType::I8 && cache.v_pages.dtype == DType::I8,
          "INT8 code planes are I8");
    check(cache.k_scale_pages.dtype == DType::FP16 &&
              cache.v_scale_pages.dtype == DType::FP16,
          "INT8 scale planes are FP16");
    check(cache.index_k_pages.dtype == DType::BF16, "index-K plane must stay BF16");
    check(cache.k_pages.ne[0] == detail::TextConfig::head_dim && cache.k_pages.ne[1] == 64 &&
              cache.k_pages.ne[2] == heads && cache.k_pages.ne[3] == static_cast<int>(pages),
          "INT8 K code plane shape");
    check(cache.k_scale_pages.ne[0] == detail::TextConfig::head_dim / 64 &&
              cache.k_scale_pages.ne[1] == 64 && cache.k_scale_pages.ne[2] == heads &&
              cache.k_scale_pages.ne[3] == static_cast<int>(pages),
          "INT8 scale plane shape");
    check(cache.page_table.data == cache.token_page_table.data,
          "the full-device identity path shares the token and index page table");
    check(cache.k_scale_pages.data != nullptr && cache.v_scale_pages.data != nullptr,
          "INT8 scale planes were not allocated");

    const std::uint64_t per_layer_planes =
        cache.k_pages.bytes() + cache.v_pages.bytes() + cache.k_scale_pages.bytes() +
        cache.v_scale_pages.bytes();
    check(int8_state.kv_payload_bytes() >= per_layer_planes, "INT8 KV payload omits a plane");

    // Reset clears every token plane, including the new scale planes.
    write_plane(cache.k_pages, 0x5a, device.stream);
    write_plane(cache.v_pages, 0x5a, device.stream);
    write_plane(cache.k_scale_pages, 0x5a, device.stream);
    write_plane(cache.v_scale_pages, 0x5a, device.stream);
    write_plane(cache.index_k_pages, 0x5a, device.stream);
    CUDA_CHECK(cudaStreamSynchronize(device.stream));
    int8_state.reset();
    check(plane_is_zero(int8_state.cache(0).k_pages, device.stream), "reset left K codes");
    check(plane_is_zero(int8_state.cache(0).v_pages, device.stream), "reset left V codes");
    check(plane_is_zero(int8_state.cache(0).k_scale_pages, device.stream),
          "reset left K scales");
    check(plane_is_zero(int8_state.cache(0).v_scale_pages, device.stream),
          "reset left V scales");
    check(plane_is_zero(int8_state.cache(0).index_k_pages, device.stream),
          "reset left the index-K plane");

    // BF16 is the default path and uses twice the code-plane bytes for the same geometry.
    rt::TextState bf16_state(device, model, capacity_tokens, /*forward_tokens=*/64, /*tp=*/1,
                             /*rank=*/0, /*replay_width=*/1);
    check(bf16_state.kv_cache() == KvCacheStorage::BFloat16, "default state is not BF16");
    const ops::QsaCacheView bf16_cache = bf16_state.cache(0);
    check(bf16_cache.storage == ops::QsaKvStorage::Bf16Fp16, "BF16 cache view storage profile");
    check(bf16_cache.k_scale_pages.data == nullptr && bf16_cache.v_scale_pages.data == nullptr,
          "BF16 cache view should not expose scale planes");
    check(int8_state.kv_payload_bytes() < bf16_state.kv_payload_bytes(),
          "INT8 KV payload is not smaller than BF16 for the same capacity");

    // The optional host tier carries all four INT8 planes through the same page cache.
    const std::uint32_t device_groups = 4;
    rt::TextState split_state(device, model, capacity_tokens, /*forward_tokens=*/64, /*tp=*/1,
                              /*rank=*/0, /*replay_width=*/1, device_groups, /*host_mib=*/0,
                              KvCacheStorage::Int8Group64);
    check(split_state.qsa_host_tier_active(), "INT8 split state did not activate the host tier");
    const ops::QsaCacheView split_cache = split_state.cache(0);
    check(split_cache.storage == ops::QsaKvStorage::Int8Group64,
          "INT8 host-tier cache view storage profile");
    check(split_cache.k_pages.ne[3] == static_cast<int>(device_groups) &&
              split_cache.k_scale_pages.ne[3] == static_cast<int>(device_groups),
          "INT8 host-tier planes are not sized to the device extent");
    check(split_cache.index_k_pages.ne[3] == static_cast<int>(pages),
          "INT8 host-tier index plane is not sized to the logical extent");
    check(split_state.qsa_page_cache(0) != nullptr && split_state.qsa_page_cache(0)->storage() ==
                                                          ops::QsaKvStorage::Int8Group64,
          "INT8 host-tier page cache storage profile");
    split_state.reset();
    check(split_state.qsa_page_cache(0)->device_page_count() == 0,
          "INT8 host-tier reset left device pages behind");
}

void check_tp2_multi_qsa(ninfer::DeviceContext& device) {
    using ninfer::KvCacheStorage;
    std::array<float, ops::kPleShards> divisors{};
    detail::Variant::ModelView model = make_model(divisors, /*loaded_layers=*/8);
    constexpr std::uint32_t kPageTokens = detail::Variant::kv_page_tokens;
    const std::uint32_t capacity_tokens = 8 * kPageTokens;
    const std::uint32_t logical_pages = capacity_tokens / kPageTokens + 1;

    rt::TextState state(device, model, capacity_tokens, /*forward_tokens=*/64, /*tp=*/2,
                        /*rank=*/0, /*replay_width=*/1, /*device_page_groups=*/0,
                        /*host_mib=*/0, KvCacheStorage::Int8Group64);
    check(state.qsa_slot(3) == 0 && state.qsa_slot(7) == 1,
          "the 8-layer harness should map layers 3 and 7 to two QSA slots");
    expect_throw<std::invalid_argument>("non-QSA layer has a QSA slot",
                                       [&] { (void)state.qsa_slot(2); });
    const ops::QsaCacheView first  = state.cache(0);
    const ops::QsaCacheView second = state.cache(1);
    check(first.k_pages.ne[2] == 1 && second.k_pages.ne[2] == 1,
          "TP2 INT8 cache is not one KV head per rank");
    check(first.k_scale_pages.ne[0] == detail::TextConfig::head_dim / 64,
          "TP2 INT8 per-rank scale groups changed");

    const auto offset = [](const ninfer::Tensor& a, const ninfer::Tensor& b) {
        return reinterpret_cast<std::uintptr_t>(b.data) -
               reinterpret_cast<std::uintptr_t>(a.data);
    };
    const std::uintptr_t code_stride =
        static_cast<std::uintptr_t>(detail::TextConfig::head_dim) * 64 * 1 * logical_pages;
    const std::uintptr_t scale_stride =
        static_cast<std::uintptr_t>(detail::TextConfig::head_dim / 64) * 64 * 1 *
        logical_pages * 2;
    const std::uintptr_t index_stride =
        static_cast<std::uintptr_t>(detail::TextConfig::index_head_dim) * 16 * 1 *
        logical_pages * 2;
    check(offset(first.k_pages, second.k_pages) == code_stride,
          "TP2 INT8 K layer offset is wrong");
    check(offset(first.v_pages, second.v_pages) == code_stride,
          "TP2 INT8 V layer offset is wrong");
    check(offset(first.k_scale_pages, second.k_scale_pages) == scale_stride,
          "TP2 INT8 K scale layer offset is wrong");
    check(offset(first.index_k_pages, second.index_k_pages) == index_stride,
          "TP2 INT8 index layer offset is wrong");
    state.reset();
}

void check_capacity_curve(ninfer::DeviceContext& device) {
    using ninfer::EngineOptions;
    using ninfer::KvCacheStorage;
    namespace variant = ninfer::targets::qwen3_8_flash_next::detail;

    EngineOptions options;
    options.device          = device.device;
    options.tp              = 2;
    options.max_context     = 8 * variant::Variant::kv_page_tokens;
    options.max_concurrency = 1;
    options.prefill_chunk   = 64;
    options.kv_cache        = KvCacheStorage::Int8Group64;

    const auto int8_planner = rt::make_sequence_planner_impl(
        device, options, variant::Variant::WeightsProfile::Nvfp4);
    const auto& int8_curve = int8_planner->curve;
    check(int8_curve.main_page_token_bytes == 405504,
          "TP2 INT8 token page-group bytes are not 405504");
    check(int8_curve.main_page_resident_bytes == 49152,
          "TP2 INT8 index page-group bytes changed from the BF16 49152");
    check(int8_curve.bytes_per_additional_main_page_group == 454656,
          "TP2 INT8 page-group stride is not 454656");
    check(int8_curve.minimum_device_reservation_bytes ==
              454656 * int8_curve.minimum_main_page_groups,
          "TP2 INT8 minimum reservation is not a uniform per-group cost");

    options.kv_cache = KvCacheStorage::BFloat16;
    const auto bf16_planner = rt::make_sequence_planner_impl(
        device, options, variant::Variant::WeightsProfile::Nvfp4);
    const auto& bf16_curve = bf16_planner->curve;
    check(bf16_curve.main_page_token_bytes == 786432,
          "TP2 BF16 token page-group bytes changed from 786432");
    check(bf16_curve.main_page_resident_bytes == 49152,
          "TP2 BF16 index page-group bytes changed from 49152");
    check(bf16_curve.bytes_per_additional_main_page_group == 835584,
          "TP2 BF16 page-group stride changed from 835584");

    const std::uint32_t groups = int8_curve.minimum_main_page_groups;
    const auto bf16_plan = rt::finalize_sequence_plan_impl(
        rt::make_sequence_planner_impl(device, options, variant::Variant::WeightsProfile::Nvfp4),
        groups, 0);
    options.kv_cache = KvCacheStorage::Int8Group64;
    const auto int8_plan = rt::finalize_sequence_plan_impl(
        rt::make_sequence_planner_impl(device, options, variant::Variant::WeightsProfile::Nvfp4),
        groups, 0);
    check(int8_plan->kv_cache == KvCacheStorage::Int8Group64,
          "finalized INT8 plan did not retain the storage profile");
    check(int8_plan->device_reservation_bytes == int8_curve.reservation_bytes(groups),
          "finalized TP2 INT8 reservation does not match the curve");
    check(int8_plan->device_reservation_bytes < bf16_plan->device_reservation_bytes,
          "the TP2 BF16 plan should reserve more than the INT8 plan");

    // Split extent: only the token planes shrink; the index plane is charged for every logical
    // page group (including the trailing QSA page).
    const std::uint32_t resident = groups - 1;
    const auto split = rt::finalize_sequence_plan_impl(
        rt::make_sequence_planner_impl(device, options, variant::Variant::WeightsProfile::Nvfp4),
        groups, resident);
    check(split->resident_page_groups == resident, "INT8 split did not retain the resident extent");
    check(split->device_reservation_bytes ==
              int8_curve.resident_reservation_bytes(resident, groups + 1),
          "TP2 INT8 split reservation does not match the curve");
    check(split->device_reservation_bytes ==
              static_cast<std::size_t>(resident) * 405504 +
                  static_cast<std::size_t>(groups + 1) * 49152 +
                  int8_curve.resident_fixed_bytes +
                  static_cast<std::size_t>(resident) * int8_curve.resident_per_token_page_bytes +
                  static_cast<std::size_t>(groups + 1) *
                      int8_curve.resident_per_logical_page_bytes,
          "TP2 INT8 split reservation is not a token/resident split");

    // TP1 is a real per-rank geometry with two KV heads. The curve must scale with the rank shard
    // instead of keeping the TP2 bytes.
    options.tp = 1;
    options.kv_cache = KvCacheStorage::Int8Group64;
    const auto int8_tp1 = rt::make_sequence_planner_impl(
        device, options, variant::Variant::WeightsProfile::Nvfp4);
    check(int8_tp1->curve.main_page_token_bytes == 811008,
          "TP1 INT8 token page-group bytes are not 811008");
    check(int8_tp1->curve.bytes_per_additional_main_page_group == 860160,
          "TP1 INT8 page-group stride is not 860160");
    const auto int8_tp1_plan = rt::finalize_sequence_plan_impl(
        rt::make_sequence_planner_impl(device, options, variant::Variant::WeightsProfile::Nvfp4),
        groups, 0);
    check(int8_tp1_plan->device_reservation_bytes ==
              int8_tp1->curve.reservation_bytes(groups),
          "finalized TP1 INT8 reservation does not match the TP1 curve");
    options.kv_cache = KvCacheStorage::BFloat16;
    const auto bf16_tp1 = rt::make_sequence_planner_impl(
        device, options, variant::Variant::WeightsProfile::Nvfp4);
    check(bf16_tp1->curve.main_page_token_bytes == 1572864,
          "TP1 BF16 token page-group bytes are not 1572864");
    check(bf16_tp1->curve.bytes_per_additional_main_page_group == 1622016,
          "TP1 BF16 page-group stride is not 1622016");

    // Speculative decoding and prefix caching still copy 2-byte logical planes.
    options.tp = 2;
    options.kv_cache = KvCacheStorage::Int8Group64;
    const auto expect_rejected = [&](auto mutate, const char* label) {
        EngineOptions rejected = options;
        mutate(rejected);
        expect_throw<std::invalid_argument>(label, [&] {
            (void)rt::make_sequence_planner_impl(device, rejected,
                                                 variant::Variant::WeightsProfile::Nvfp4);
        });
    };
    expect_rejected([](EngineOptions& o) { o.speculative.backend = ninfer::SpeculativeBackend::Mtp; },
                    "INT8 planner accepted MTP");
    expect_rejected([](EngineOptions& o) { o.speculative.backend = ninfer::SpeculativeBackend::DFlash; },
                    "INT8 planner accepted DFlash");
    expect_rejected([](EngineOptions& o) { o.speculative.backend = ninfer::SpeculativeBackend::DFlash2; },
                    "INT8 planner accepted DFlash2");
    expect_rejected([](EngineOptions& o) { o.prefix_cache.enabled = true; },
                    "INT8 planner accepted prefix caching");
    expect_rejected([](EngineOptions& o) { o.prefix_cache.host_cache_mib = 1024; },
                    "INT8 planner accepted a prefix host tier");
    expect_rejected([](EngineOptions& o) { o.create_shared_host_tier = true; },
                    "INT8 planner accepted a shared host tier");

    // TP4 cannot split TextConfig::kv_heads == 2 across four ranks. Both storage profiles must
    // reject it in the planner entry, before a meaningless capacity curve is built.
    expect_rejected([](EngineOptions& o) { o.tp = 4; },
                    "INT8 planner accepted TP4 with two KV heads");
    expect_rejected([](EngineOptions& o) {
        o.tp = 4;
        o.kv_cache = KvCacheStorage::BFloat16;
    }, "BF16 planner accepted TP4 with two KV heads");
}

int run(ninfer::DeviceContext& device) {
    std::array<float, ops::kPleShards> divisors{};
    detail::Variant::ModelView model = make_model(divisors);
    check_int8_state(device, model);
    check_tp2_multi_qsa(device);
    check_capacity_curve(device);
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
