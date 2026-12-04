#pragma once

#include "ninfer/ops/qsa.h"
#include "targets/qwen4_exp/impl/runtime/layouts.h"
#include "targets/qwen4_exp/impl/runtime/workspace_recipe.h"

#include <algorithm>
#include <memory>
#include <stdexcept>

namespace ninfer::targets::qwen4_exp::detail::NINFER_QWEN4EXP_RUNTIME_NS {

namespace {

inline std::uint32_t groups_for(std::uint32_t tokens, std::uint32_t page_tokens) {
    if (page_tokens == 0) { return 0; }
    return (tokens + page_tokens - 1) / page_tokens;
}

} // namespace

[[nodiscard]] std::unique_ptr<qwen4_exp::detail::SequencePlannerImpl<Variant>>
make_sequence_planner_impl(DeviceContext& device, const EngineOptions& options,
                           WeightsProfile weights_profile) {
    if (options.max_context == 0 || options.max_context > kMaximumContext) {
        throw std::invalid_argument("qwen4_exp family cannot plan a context beyond its native capacity");
    }
    if (options.tp < 1 || options.tp > static_cast<int>(kMaximumDevices)) {
        throw std::invalid_argument("qwen4_exp family requires tensor-parallel width in [1, 4]");
    }
    // The text state splits KV heads across ranks, so a width that does not divide the KV head
    // count can never be realized. Reject it here, before a meaningless capacity curve is planned.
    if (Variant::TextConfig::kv_heads % options.tp != 0) {
        throw std::invalid_argument(
            "qwen4_exp family tensor-parallel width must divide the KV head count");
    }
    if (options.max_concurrency != 1) {
        throw std::invalid_argument(
            "qwen4_exp family serves one active request; EngineOptions.max_concurrency must be 1");
    }
    if (options.kv_cache != KvCacheStorage::BFloat16 &&
        options.kv_cache != KvCacheStorage::Int8Group64) {
        throw std::invalid_argument(
            "qwen4_exp supports only BFloat16 or Int8Group64 KV cache storage");
    }
    if (options.kv_cache == KvCacheStorage::Int8Group64) {
        // The MTP/DFlash state transaction and the prefix publish/restore copies still move the
        // token K/V planes as 2-byte logical pages. Until M4 every such path is rejected instead of
        // silently reinterpreting an INT8 code plane or dropping its scale plane.
        if (options.speculative.backend != SpeculativeBackend::None) {
            throw std::invalid_argument(
                "qwen4_exp INT8-G64 KV does not support speculative decoding yet");
        }
        if (options.prefix_cache.enabled || options.prefix_cache.host_cache_mib != 0 ||
            options.shared_host_tier != nullptr || options.create_shared_host_tier) {
            throw std::invalid_argument(
                "qwen4_exp INT8-G64 KV does not support prefix caching yet");
        }
    }
    // A host-tier budget without a resident split has nothing to size and would be silently
    // ignored; reject it explicitly.
    if (options.kv_host_mib != 0 && options.kv_resident_tokens == 0) {
        throw std::invalid_argument("kv_host_mib requires kv_resident_tokens");
    }
    auto planner = std::make_unique<qwen4_exp::detail::SequencePlannerImpl<Variant>>();
    planner->inputs = SequencePlanningInputs{
        .weights_profile = weights_profile,
        .kv_cache        = options.kv_cache,
        .capacity        = options.max_context,
        .max_concurrency = options.max_concurrency,
        .prefill_chunk   = static_cast<std::uint32_t>(
            align_up(options.prefill_chunk, kPrefillChunkAlignment)),
        .host_mib        = options.kv_host_mib,
        // M2 hosts speculative/provisional KV and prefix publish/restore on device only. This is
        // checked against the *resolved* extent in finalize, so a `kv_resident_tokens` request that
        // the floor/cap folds back to the logical plan stays on the device-only path. A prefix
        // host tier also activates on `prefix_cache.host_cache_mib` or a shared/create request even
        // when `prefix_cache.enabled` is false, so the gate covers every activation input.
        .host_tier_scope_ok =
            options.speculative.backend == SpeculativeBackend::None &&
            !options.prefix_cache.enabled &&
            options.prefix_cache.host_cache_mib == 0 &&
            options.shared_host_tier == nullptr &&
            !options.create_shared_host_tier,
        .device          = device.device,
        .tp              = options.tp,
    };

    const std::uint32_t minimum_groups =
        std::max(1U, groups_for(options.max_context, Variant::kv_page_tokens));
    const std::uint32_t maximum_groups =
        std::max(minimum_groups, groups_for(kMaximumContext, Variant::kv_page_tokens));

    // One row can select up to kQsaSelectionCapacity blocks, each a distinct logical page; the
    // write span and its tail add the chunk footprint. Keep the device extent at or above this so a
    // grouped attention launch always has a slot for every page it pins.
    const std::uint32_t resident_floor =
        std::min<std::uint32_t>(ops::kQsaSelectionCapacity, maximum_groups) +
        groups_for(planner->inputs.prefill_chunk, Variant::kv_page_tokens) + 2U;

    // Active-path device metadata. Each QSA layer owns a logical->slot token table, and after the
    // pool's unused block table is sized to the device extent it owns one more I32 per device
    // page; the shared index page table is logical-page sized. Tails and span records are fixed.
    // These mirror TextState's host-tier allocation exactly and are charged only on the resident
    // path, so `kv_resident_tokens == 0` keeps the historical device-only reservation bytes.
    constexpr std::size_t kRecordBatch = 1;
    const std::size_t qsa_tail_bytes =
        static_cast<std::size_t>(Variant::TextConfig::index_head_dim) * 4 * kRecordBatch * 2;
    const std::size_t qsa_tail_rope_bytes = 3 * kRecordBatch * 4;
    const std::size_t forward_tokens =
        std::max<std::uint32_t>(planner->inputs.prefill_chunk, 1U);
    const std::size_t resident_fixed_bytes =
        static_cast<std::size_t>(Variant::qsa_layers) * (qsa_tail_bytes + qsa_tail_rope_bytes) +
        qsa_tail_bytes + qsa_tail_rope_bytes +
        static_cast<std::size_t>(Variant::TextConfig::index_head_dim) * forward_tokens *
            kRecordBatch * 2 +
        3 * forward_tokens * kRecordBatch * 4 + kRecordBatch * 4;

    const std::uint32_t tp = static_cast<std::uint32_t>(options.tp);
    const bool int8_kv = options.kv_cache == KvCacheStorage::Int8Group64;
    const std::size_t page_token_bytes =
        int8_kv ? Variant::main_page_token_bytes_int8_for_tp(tp)
                : Variant::main_page_token_bytes_for_tp(tp);
    const std::size_t page_resident_bytes =
        int8_kv ? Variant::main_page_resident_bytes_int8_for_tp(tp)
                : Variant::main_page_resident_bytes_for_tp(tp);
    const std::size_t per_group_bytes =
        int8_kv ? Variant::bytes_per_main_page_group_int8_for_tp(tp)
                : Variant::bytes_per_main_page_group_for_tp(tp);
    const std::size_t minimum_group_bytes = per_group_bytes;

    planner->curve = runtime::SequenceCapacityCurve{
        .main_page_tokens                   = Variant::kv_page_tokens,
        .minimum_main_page_groups           = minimum_groups,
        .maximum_main_page_groups           = maximum_groups,
        .minimum_resident_main_page_groups  = resident_floor,
        .main_page_token_bytes              = page_token_bytes,
        .main_page_resident_bytes           = page_resident_bytes,
        .minimum_device_reservation_bytes   = minimum_group_bytes +
                                              static_cast<std::size_t>(minimum_groups - 1) *
                                                  per_group_bytes,
        .bytes_per_additional_main_page_group = per_group_bytes,
        .resident_fixed_bytes               = resident_fixed_bytes,
        .resident_per_token_page_bytes      =
            static_cast<std::size_t>(Variant::qsa_layers) * sizeof(std::int32_t),
        .resident_per_logical_page_bytes    =
            static_cast<std::size_t>(Variant::qsa_layers + 1) * sizeof(std::int32_t),
    };
    return planner;
}

[[nodiscard]] std::unique_ptr<SequencePlanImpl>
finalize_sequence_plan_impl(std::unique_ptr<qwen4_exp::detail::SequencePlannerImpl<Variant>> planner,
                            std::uint32_t main_page_groups, std::uint32_t resident_page_groups) {
    if (planner == nullptr) { throw std::logic_error("qwen4_exp sequence planner is empty"); }
    const runtime::SequenceCapacityCurve& curve = planner->curve;
    if (main_page_groups < curve.minimum_main_page_groups ||
        main_page_groups > curve.maximum_main_page_groups) {
        throw std::invalid_argument("qwen4_exp main page group count is outside the capacity curve");
    }
    if (resident_page_groups == 0) { resident_page_groups = main_page_groups; }
    if (resident_page_groups > main_page_groups) {
        throw std::invalid_argument(
            "qwen4_exp resident page group count exceeds the logical capacity");
    }
    if (resident_page_groups < main_page_groups && !planner->inputs.host_tier_scope_ok) {
        throw std::invalid_argument(
            "kv_resident_tokens host-tier paging is not supported with speculative decoding, "
            "prefix caching, or a prefix host tier (prefix_cache.enabled, "
            "prefix_cache.host_cache_mib, shared_host_tier, create_shared_host_tier)");
    }

    auto plan = std::make_unique<SequencePlanImpl>();
    plan->weights_profile = planner->inputs.weights_profile;
    plan->kv_cache        = planner->inputs.kv_cache;
    plan->capacity        = curve.resolved_tokens(main_page_groups);
    plan->kv_capacity     = curve.resolved_tokens(main_page_groups);
    plan->main_page_groups = main_page_groups;
    plan->resident_page_groups = resident_page_groups;
    plan->host_mib         = planner->inputs.host_mib;
    plan->max_concurrency = planner->inputs.max_concurrency;
    plan->prefill_chunk   = planner->inputs.prefill_chunk;
    plan->device          = planner->inputs.device;
    plan->tp              = planner->inputs.tp;
    plan->device_reservation_bytes =
        resident_page_groups == main_page_groups
            ? curve.reservation_bytes(main_page_groups)
            : curve.resident_reservation_bytes(resident_page_groups, main_page_groups + 1U);
    const WorkspaceRecipe recipe =
        text_workspace_recipe(planner->inputs.prefill_chunk, planner->inputs.max_concurrency);
    plan->workspace_capacity_bytes = recipe.lane_capacity_bytes;
    plan->activation_capacity_bytes = text_activation_capacity_bytes(planner->inputs.prefill_chunk);
    plan->request_transient_capacity_bytes = recipe.request_transient_capacity_bytes;
    return plan;
}

} // namespace ninfer::targets::qwen4_exp::detail::NINFER_QWEN4EXP_RUNTIME_NS
