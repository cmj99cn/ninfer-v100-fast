#pragma once

#include "runtime/contract/types.h"
#include "targets/qwen4_exp/impl/runtime/instance.h"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace ninfer::targets::qwen4_exp::detail::NINFER_QWEN4EXP_RUNTIME_NS {

struct SequencePlanningInputs {
    WeightsProfile weights_profile;
    KvCacheStorage kv_cache      = KvCacheStorage::BFloat16;
    std::uint32_t capacity        = 0;
    std::uint32_t max_concurrency = 1;
    std::uint32_t prefill_chunk   = 0;
    std::uint32_t host_mib        = 0;
    // True when speculative decoding is disabled and prefix caching is off, i.e. the M2 host-tier
    // scope. Only enforced when the resolved device extent is actually below the logical plan.
    bool host_tier_scope_ok       = true;
    int device                    = 0;
    int tp                        = 1;
};

} // namespace ninfer::targets::qwen4_exp::detail::NINFER_QWEN4EXP_RUNTIME_NS

namespace ninfer::targets::qwen4_exp::detail {

template <>
struct SequencePlanImpl<NINFER_QWEN4EXP_VARIANT> {
    typename NINFER_QWEN4EXP_VARIANT::WeightsProfile weights_profile;
    KvCacheStorage kv_cache                = KvCacheStorage::BFloat16;
    std::uint32_t capacity                 = 0;
    std::uint32_t kv_capacity              = 0;
    std::uint32_t main_page_groups         = 0;
    // Device-resident Main KV extent. Equal to `main_page_groups` unless the caller decoupled the
    // device budget from the admitted logical capacity; `capacity`/`kv_capacity` stay logical.
    std::uint32_t resident_page_groups     = 0;
    // Pinned host slab budget for the KV host tier, per rank. `0` sizes each QSA layer's slab for
    // every logical page.
    std::uint32_t host_mib                 = 0;
    std::uint32_t max_concurrency          = 1;
    std::uint32_t prefill_chunk            = 0;
    int device                             = 0;
    int tp                                 = 1;
    std::size_t device_reservation_bytes   = 0;
    std::size_t workspace_capacity_bytes   = 0;
    std::size_t activation_capacity_bytes  = 0;
    std::size_t request_transient_capacity_bytes = 0;
};

template <>
struct SequencePlannerImpl<NINFER_QWEN4EXP_VARIANT> {
    NINFER_QWEN4EXP_RUNTIME_NS::SequencePlanningInputs inputs;
    runtime::SequenceCapacityCurve curve;
};

} // namespace ninfer::targets::qwen4_exp::detail

namespace ninfer::targets::qwen4_exp::detail::NINFER_QWEN4EXP_RUNTIME_NS {

using SequencePlanImpl = qwen4_exp::detail::SequencePlanImpl<Variant>;

[[nodiscard]] std::unique_ptr<qwen4_exp::detail::SequencePlannerImpl<Variant>>
make_sequence_planner_impl(DeviceContext& device, const EngineOptions& options,
                           WeightsProfile weights_profile);
[[nodiscard]] std::unique_ptr<SequencePlanImpl>
finalize_sequence_plan_impl(std::unique_ptr<qwen4_exp::detail::SequencePlannerImpl<Variant>> planner,
                            std::uint32_t main_page_groups, std::uint32_t resident_page_groups);

} // namespace ninfer::targets::qwen4_exp::detail::NINFER_QWEN4EXP_RUNTIME_NS
