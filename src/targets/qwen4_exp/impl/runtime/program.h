#pragma once

#include "core/cyclic_kv_cache.h"
#include "runtime/contract/transient_region.h"
#include "runtime/contract/types.h"
#include "runtime/prefix_cache/prefix_index.h"
#include "runtime/prefix_cache/shared_host_tier.h"
#include "targets/qwen4_exp/impl/runtime/instance.h"
#include "targets/qwen4_exp/impl/runtime/layouts.h"
#include "targets/qwen4_exp/impl/runtime/prefix_cache_impl.h"
#include "targets/qwen4_exp/impl/runtime/sampling.h"
#include "targets/qwen4_exp/impl/runtime/sampling_state.h"
#include "targets/qwen4_exp/impl/runtime/state_image.h"
#include "targets/qwen4_exp/impl/runtime/text_context.h"
#include "targets/qwen4_exp/impl/runtime/workspace_recipe.h"
#include "targets/qwen3_8_flash_next/impl/dflash2_draft.h"

#include <array>
#include <cstddef>
#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::targets::qwen4_exp::detail {

template <>
struct RequestBasePlanImpl<NINFER_QWEN4EXP_VARIANT> {
    runtime::RequestPlanSummary summary;
    ops::SamplingConfig sampling{};
    PrefixReusePath reuse          = PrefixReusePath::FullReset;
    std::uint32_t reuse_base       = 0;
    std::uint64_t manifest_id      = 0;
};

template <>
struct RequestPlanImpl<NINFER_QWEN4EXP_VARIANT> {
    runtime::RequestPlanSummary summary;
    ops::SamplingConfig sampling{};
    PrefixReusePath reuse          = PrefixReusePath::FullReset;
    std::uint32_t reuse_base       = 0;
    std::uint64_t manifest_id      = 0;
};

} // namespace ninfer::targets::qwen4_exp::detail

namespace ninfer::targets::qwen3_8_flash_next::detail {
class MtpDraft;
class DFlash2Draft;
}

namespace ninfer::targets::qwen4_exp::detail::NINFER_QWEN4EXP_RUNTIME_NS {

class GraphDecodeController;

using RequestBasePlanImpl = qwen4_exp::detail::RequestBasePlanImpl<Variant>;
using RequestPlanImpl     = qwen4_exp::detail::RequestPlanImpl<Variant>;

struct LaneState {
    TextLaneContext context;
    runtime::TransientRegion transient;
    GenerationTimings timings;
    ops::SamplingConfig sampling{};
    std::vector<std::uint64_t> block_hashes;
    std::uint32_t capture_frontier = 0;
    PrefixReusePath reuse = PrefixReusePath::FullReset;
    std::uint32_t reuse_base = 0;
    std::uint64_t manifest_id = 0;
    TokenId last_round_token = 0;
    bool has_last_round_token = false;
    bool active = false;
};

struct Dflash2PhaseDiag {
    bool enabled        = false;
    bool pending        = false;
    bool pending_drafts = false;
    bool in_decode      = false;
    cudaEvent_t round_begin       = nullptr;
    cudaEvent_t propose_begin     = nullptr;
    cudaEvent_t propose_end       = nullptr;
    cudaEvent_t verify_begin      = nullptr;
    cudaEvent_t verify_end        = nullptr;
    cudaEvent_t commit_begin      = nullptr;
    cudaEvent_t commit_end        = nullptr;
    cudaEvent_t materialize_begin = nullptr;
    cudaEvent_t materialize_end   = nullptr;
    double propose_ms             = 0.0;
    double propose_host_ms        = 0.0;
    double verify_ms              = 0.0;
    double commit_ms              = 0.0;
    double materialize_ms         = 0.0;
    double total_ms               = 0.0;
    std::uint64_t rounds          = 0;
    std::uint64_t tokens          = 0;
    std::uint64_t pending_tokens  = 0;
};

class ProgramImplCore {
public:
    ProgramImplCore(const std::array<const ModelView*, kMaximumDevices>& models,
                    WeightsProfile weights_profile, std::unique_ptr<SequencePlanImpl> plan,
                    ExecutionContext& execution, const EngineOptions& options);
    ~ProgramImplCore() noexcept;

    [[nodiscard]] RequestBasePlan
    plan_request_base(const PreparedPrompt& prompt,
                      const runtime::ResolvedExecutionOptions& options);
    [[nodiscard]] RequestPlan plan_request_for_lane(std::uint32_t lane,
                                                     const PreparedPrompt& prompt,
                                                     const RequestBasePlan& base);
    [[nodiscard]] bool can_admit_lane(std::uint32_t lane,
                                      const RequestPlan& plan) const noexcept;
    [[nodiscard]] bool
    can_admit_lane_after_retained_eviction(std::uint32_t lane,
                                           const RequestPlan& plan) const noexcept;
    [[nodiscard]] runtime::AdmissionResources admission_capacity() const noexcept;
    [[nodiscard]] runtime::AdmissionResources admission_cache_residue() const noexcept;
    [[nodiscard]] runtime::PrefillStepResult start_prefill_lane(std::uint32_t lane,
                                                                 PreparedPrompt&& prompt,
                                                                 RequestPlan&& plan,
                                                                 runtime::TransientRegion transient,
                                                                 runtime::GrammarMask grammar_mask = {});
    [[nodiscard]] runtime::PrefillStepResult advance_prefill_lane(std::uint32_t lane,
                                                                  runtime::GrammarMask grammar_mask = {});
    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_batch(std::span<const std::uint32_t> lanes,
                 std::span<const runtime::RoundBudget> budgets,
                 std::span<const runtime::GrammarMask> grammar_masks = {});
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

    [[nodiscard]] std::span<const std::uint16_t> last_round_logits_bf16() const noexcept {
        return {logits_capture_.words.data(), logits_capture_.words.size()};
    }
    void enable_logits_capture(bool enabled);
    void enable_peer_egress_check(bool enabled) noexcept { (void)enabled; }
    [[nodiscard]] std::uint64_t peer_egress_check_rounds() const noexcept { return 0; }
    [[nodiscard]] std::uint64_t peer_egress_check_mismatches() const noexcept { return 0; }

    [[nodiscard]] std::shared_ptr<SharedHostTier> shared_host_tier() const noexcept {
        return shared_tier_;
    }
    void set_shared_tier_owner(std::uint64_t owner) noexcept { shared_tier_owner_ = owner; }

private:
    [[nodiscard]] runtime::RequestPlanSummary make_summary(std::uint32_t prompt_tokens,
                                                            std::uint32_t requested_output_tokens,
                                                            std::size_t transient_bytes) const;
    [[nodiscard]] std::uint32_t page_groups_for(std::uint32_t tokens) const noexcept;
    void clear_lane(std::uint32_t lane) noexcept;
    void capture_aligned_state(std::uint32_t lane, std::uint32_t frontier);
    void publish_prefix(std::uint32_t lane) noexcept;
    [[nodiscard]] bool restore_prefix(std::uint32_t lane,
                                      const PreparedPromptData& prompt,
                                      std::uint32_t reuse_base,
                                      std::uint64_t manifest_id);
    void release_retained(std::uint32_t lane) noexcept;
    void prefill_chunk(LaneState& state, std::uint32_t begin, std::uint32_t count,
                       const ops::SamplingConfig* sampling,
                       runtime::GrammarMask grammar_mask = {});
    void reset_sampling_state();
    [[nodiscard]] const ops::SamplingConfig*
    publish_sampling(const ops::SamplingConfig& config);
    void setup_dflash2();
    void setup_prefix_cache();
    void dflash2_capture_committed(std::uint32_t start_position, std::int32_t count);
    TokenId decode_dflash2(LaneState& state, const runtime::RoundBudget& budget,
                           std::vector<TokenId>& committed);

    WeightsProfile weights_profile_;
    std::array<const ModelView*, kMaximumDevices> models_{};
    ExecutionContext& execution_;
    EngineOptions options_;
    std::unique_ptr<SequencePlanImpl> plan_;
    std::array<LaneState, kMaximumConcurrency> lanes_{};
    std::array<std::unique_ptr<TextState>, kMaximumDevices> states_;
    std::array<std::unique_ptr<WorkspaceArena>, kMaximumDevices> activation_arenas_;
    std::array<std::unique_ptr<WorkspaceArena>, kMaximumDevices> work_arenas_;
    std::array<const ModelView*, kMaximumDevices> view_ptrs_{};
    std::array<TextState*, kMaximumDevices> state_ptrs_{};
    std::array<WorkspaceArena*, kMaximumDevices> activation_ptrs_{};
    std::array<WorkspaceArena*, kMaximumDevices> workspace_ptrs_{};
    std::unique_ptr<ops::CollectiveComms> comms_;
    std::unique_ptr<TextTrunk> trunk_;
    std::unique_ptr<DeviceSamplingState> sampling_state_;
    std::unique_ptr<GraphDecodeController> graph_;
    PrefixCacheSink prefix_sink_;
    std::unique_ptr<pc::PrefixIndex> prefix_index_;
    std::shared_ptr<SharedHostTier> shared_tier_;
    pc::HostPageAllocator* prefix_host_allocator_ = nullptr;
    std::uint64_t shared_tier_owner_ = 0;
    std::size_t prefix_block_rank_bytes_ = 0;
    std::size_t prefix_snapshot_rank_bytes_ = 0;
    std::array<std::unique_ptr<DeviceBuffer>, kMaximumDevices> prefix_snapshot_staging_;
    std::array<state_transaction_detail::StateImageHeader, kMaximumDevices> prefix_snapshot_headers_{};
    std::array<RetainedPrefix, kMaximumConcurrency> retained_;
    std::unique_ptr<ninfer::targets::qwen3_8_flash_next::detail::MtpDraft> mtp_draft_;
    std::unique_ptr<ninfer::targets::qwen3_8_flash_next::detail::DFlash2Draft> dflash2_draft_;
    std::unique_ptr<artifact::MaterializedArtifact> dflash2_materialized_;
    std::unique_ptr<ninfer::targets::qwen3_8_flash_next::detail::DFlash2Operands> dflash2_operands_;
    std::unique_ptr<ninfer::targets::qwen3_8_flash_next::detail::DFlash2Drafter> dflash2_drafter_;
    std::unique_ptr<WorkspaceArena> dflash2_work_;
    std::unique_ptr<WorkspaceArena> dflash2_peer_work_;
    std::unique_ptr<CyclicKVCache> dflash2_ring_;
    DeviceBuffer dflash2_ring_backing_;
    std::vector<std::int32_t> dflash2_tap_layers_;
    DeviceBuffer dflash2_features_;
    DeviceBuffer dflash2_positions_;
    DeviceBuffer dflash2_counts_;
    DeviceBuffer dflash2_lanes_;
    DeviceBuffer dflash2_anchors_;
    DeviceBuffer dflash2_frontiers_;
    DeviceBuffer dflash2_valid_;
    DeviceBuffer dflash2_ids_;
    DeviceBuffer dflash2_block_positions_;
    DeviceBuffer dflash2_drafts_;
    DeviceBuffer dflash2_candidates_;
    DeviceBuffer dflash2_proposal_q_;
    DeviceBuffer dflash2_confidence_;
    DeviceBuffer dflash2_sampling_;
    std::uint32_t dflash2_window_     = 0;
    std::uint32_t dflash2_feature_width_ = 0;
    SpeculativeStats dflash2_stats_{};
    Dflash2PhaseDiag dflash2_phase_diag_{};
    std::array<std::unique_ptr<DeviceBuffer>, kMaximumDevices> residual_sinks_;
    std::uint32_t mtp_draft_window_ = 0;
    SpeculativeStats mtp_stats_{};
    LastStageCapture logits_capture_;
    std::vector<TokenId> round_tokens_;
    std::vector<TokenId> padded_tokens_;
    std::vector<std::int32_t> round_row_counts_;
    std::uint64_t last_prefill_tokens_ = 0;
    double last_prefill_seconds_       = 0.0;
    std::uint32_t graph_warm_steps_    = 0;
};

} // namespace ninfer::targets::qwen4_exp::detail::NINFER_QWEN4EXP_RUNTIME_NS

namespace ninfer::targets::qwen4_exp::detail {

template <>
class ProgramImpl<NINFER_QWEN4EXP_VARIANT> final : public NINFER_QWEN4EXP_RUNTIME_NS::ProgramImplCore {
public:
    using NINFER_QWEN4EXP_RUNTIME_NS::ProgramImplCore::ProgramImplCore;
};

} // namespace ninfer::targets::qwen4_exp::detail
