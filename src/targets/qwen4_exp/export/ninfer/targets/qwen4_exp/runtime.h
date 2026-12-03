#pragma once

#include "core/device.h"
#include "runtime/contract/transient_region.h"
#include "runtime/contract/types.h"
#include <ninfer/targets/qwen4_exp/frontend.h>
#include <ninfer/targets/qwen4_exp/model_view.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace ninfer {
struct DeviceContext;
struct ExecutionContext;
}

namespace ninfer::targets::qwen4_exp {

struct GraphExecutionProfile {
    std::uint32_t min            = 0;
    std::uint32_t max            = 0;
    std::uint32_t topology_class = 0;
};

namespace detail {
template <class Variant>
struct SequencePlanImpl;
template <class Variant>
struct SequencePlannerImpl;
template <class Variant>
struct RequestBasePlanImpl;
template <class Variant>
struct RequestPlanImpl;
template <class Variant>
class ProgramImpl;
} // namespace detail

template <class Variant>
class SequencePlanner;

template <class Variant>
class SequencePlan {
public:
    SequencePlan(SequencePlan&&) noexcept;
    SequencePlan& operator=(SequencePlan&&) noexcept;
    ~SequencePlan();

    SequencePlan(const SequencePlan&)            = delete;
    SequencePlan& operator=(const SequencePlan&) = delete;

    [[nodiscard]] std::uint32_t capacity() const noexcept;
    [[nodiscard]] std::uint32_t kv_capacity() const noexcept;
    [[nodiscard]] std::uint32_t max_concurrency() const noexcept;
    [[nodiscard]] std::size_t device_reservation_bytes() const noexcept;
    [[nodiscard]] std::size_t workspace_capacity_bytes() const noexcept;
    [[nodiscard]] std::size_t request_transient_capacity_bytes() const noexcept;

public:
    explicit SequencePlan(std::unique_ptr<detail::SequencePlanImpl<Variant>> impl) noexcept;
    std::unique_ptr<detail::SequencePlanImpl<Variant>> impl_;

    template <class V>
    friend class SequencePlanner;
    template <class V>
    friend class detail::ProgramImpl;
};

template <class Variant>
class SequencePlanner {
public:
    SequencePlanner(SequencePlanner&&) noexcept;
    SequencePlanner& operator=(SequencePlanner&&) noexcept;
    ~SequencePlanner();

    SequencePlanner(const SequencePlanner&)            = delete;
    SequencePlanner& operator=(const SequencePlanner&) = delete;

    [[nodiscard]] const runtime::SequenceCapacityCurve& capacity_curve() const noexcept;
    // `resident_page_groups` selects the device-resident extent. `0` (the default) keeps it equal
    // to the logical `main_page_groups`, preserving the historical single-extent plan.
    [[nodiscard]] SequencePlan<Variant>
    finalize(std::uint32_t main_page_groups, std::uint32_t resident_page_groups = 0) &&;

public:
    explicit SequencePlanner(std::unique_ptr<detail::SequencePlannerImpl<Variant>> impl) noexcept;
    std::unique_ptr<detail::SequencePlannerImpl<Variant>> impl_;

    template <class V>
    friend SequencePlanner<V> make_sequence_planner(DeviceContext&, const EngineOptions&,
                                                     typename V::WeightsProfile);
};

template <class Variant>
class RequestBasePlan {
public:
    RequestBasePlan(RequestBasePlan&&) noexcept;
    RequestBasePlan& operator=(RequestBasePlan&&) noexcept;
    ~RequestBasePlan();

    RequestBasePlan(const RequestBasePlan&)            = delete;
    RequestBasePlan& operator=(const RequestBasePlan&) = delete;

    [[nodiscard]] const runtime::RequestPlanSummary& summary() const noexcept;

public:
    explicit RequestBasePlan(std::unique_ptr<detail::RequestBasePlanImpl<Variant>> impl) noexcept;
    std::unique_ptr<detail::RequestBasePlanImpl<Variant>> impl_;

    template <class V>
    friend class detail::ProgramImpl;
};

template <class Variant>
class RequestPlan {
public:
    RequestPlan(RequestPlan&&) noexcept;
    RequestPlan& operator=(RequestPlan&&) noexcept;
    ~RequestPlan();

    RequestPlan(const RequestPlan&)            = delete;
    RequestPlan& operator=(const RequestPlan&) = delete;

    [[nodiscard]] const runtime::RequestPlanSummary& summary() const noexcept;

public:
    explicit RequestPlan(std::unique_ptr<detail::RequestPlanImpl<Variant>> impl) noexcept;
    std::unique_ptr<detail::RequestPlanImpl<Variant>> impl_;

    template <class V>
    friend class detail::ProgramImpl;
};

template <class Variant>
class Program {
public:
    ~Program() noexcept;

    Program(const Program&)            = delete;
    Program& operator=(const Program&) = delete;
    Program(Program&&)                 = delete;
    Program& operator=(Program&&)      = delete;

    [[nodiscard]] RequestBasePlan<Variant>
    plan_request_base(const PreparedPrompt& prompt,
                      const runtime::ResolvedExecutionOptions& options);
    [[nodiscard]] RequestPlan<Variant> plan_request_for_lane(std::uint32_t lane,
                                                             const PreparedPrompt& prompt,
                                                             const RequestBasePlan<Variant>& base);
    [[nodiscard]] bool can_admit_lane(std::uint32_t lane,
                                      const RequestPlan<Variant>& plan) const noexcept;
    [[nodiscard]] bool
    can_admit_lane_after_retained_eviction(std::uint32_t lane,
                                           const RequestPlan<Variant>& plan) const noexcept;
    [[nodiscard]] runtime::AdmissionResources admission_capacity() const noexcept;
    [[nodiscard]] runtime::AdmissionResources admission_cache_residue() const noexcept;
    [[nodiscard]] runtime::PrefillStepResult start_prefill_lane(std::uint32_t lane,
                                                                 PreparedPrompt&& prompt,
                                                                 RequestPlan<Variant>&& plan,
                                                                 runtime::TransientRegion transient,
                                                                 runtime::GrammarMask grammar_mask = {});
    [[nodiscard]] runtime::PrefillStepResult advance_prefill_lane(std::uint32_t lane,
                                                                  runtime::GrammarMask grammar_mask = {});
    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_batch(std::span<const std::uint32_t> lanes,
                 std::span<const runtime::RoundBudget> budgets,
                 std::span<const runtime::GrammarMask> grammar_masks = {});
    // Feed the forced control span into the active lane's model state and return the model-origin
    // token sampled after it. `row_major_tokens` is lane-major, `row_stride` tokens per lane.
    [[nodiscard]] runtime::ForcedControlResult
    forced_control_batch(std::span<const std::uint32_t> lanes,
                         std::span<const TokenId> row_major_tokens,
                         std::uint32_t row_stride);
    [[nodiscard]] runtime::MixedBatchResult
    decode_mixed_batch(std::span<const std::uint32_t> lanes,
                       std::span<const runtime::RoundBudget> budgets, std::uint32_t owner_lane,
                       std::span<const runtime::GrammarMask> grammar_masks = {});
    [[nodiscard]] bool supports_mixed_unit() const noexcept;
    [[nodiscard]] bool mixed_owner_eligible(std::uint32_t lane) const noexcept;
    void resolve_prefill_lane(std::uint32_t lane, bool terminal);
    void resolve_pending_batch(std::span<const std::uint32_t> lanes,
                               std::span<const std::uint32_t> accepted_tokens,
                               std::span<const std::uint8_t> terminal,
                               std::span<const std::uint8_t> cancelled);
    // Discard a pending decode/model transaction without touching output session state.
    void discard_pending_batch(std::span<const std::uint32_t> lanes) noexcept;
    void abort_lane(std::uint32_t lane) noexcept;
    [[nodiscard]] bool has_retained_lane(std::uint32_t lane) const noexcept;
    void evict_retained_lane(std::uint32_t lane) noexcept;
    [[nodiscard]] GenerationTimings generation_timings_lane(std::uint32_t lane) const noexcept;
    [[nodiscard]] SpeculativeStats speculative_stats_lane(std::uint32_t lane) const noexcept;

    [[nodiscard]] MemorySummary memory_summary() const noexcept;
    [[nodiscard]] MetricsSnapshot metrics() const noexcept;
    [[nodiscard]] PrefixProbe prefix_probe(std::span<const std::uint64_t> hashes) const;
    [[nodiscard]] CapacitySnapshot capacity_snapshot() const noexcept;

    void reset_memory_peaks() noexcept;

    [[nodiscard]] std::span<const std::uint16_t> last_round_logits_bf16() const noexcept;
    void enable_logits_capture(bool enabled);
    void enable_peer_egress_check(bool enabled) noexcept;
    [[nodiscard]] std::uint64_t peer_egress_check_rounds() const noexcept;
    [[nodiscard]] std::uint64_t peer_egress_check_mismatches() const noexcept;

    [[nodiscard]] std::shared_ptr<SharedHostTier> shared_host_tier() const noexcept;
    void set_shared_tier_owner(std::uint64_t owner) noexcept;

private:
    explicit Program(std::unique_ptr<detail::ProgramImpl<Variant>> impl) noexcept;
    std::unique_ptr<detail::ProgramImpl<Variant>> impl_;

    template <class V>
    friend std::unique_ptr<Program<V>>
    create_program(const std::array<const typename V::ModelView*, kMaximumDevices>&,
                   typename V::WeightsProfile, SequencePlan<V>&&, ExecutionContext&,
                   const EngineOptions&);
};

template <class Variant>
[[nodiscard]] SequencePlanner<Variant>
make_sequence_planner(DeviceContext& device, const EngineOptions& options,
                      typename Variant::WeightsProfile weights_profile);

template <class Variant>
[[nodiscard]] std::unique_ptr<Program<Variant>>
create_program(const std::array<const typename Variant::ModelView*, kMaximumDevices>& models,
               typename Variant::WeightsProfile weights_profile, SequencePlan<Variant>&& plan,
               ExecutionContext& execution, const EngineOptions& options);

} // namespace ninfer::targets::qwen4_exp
