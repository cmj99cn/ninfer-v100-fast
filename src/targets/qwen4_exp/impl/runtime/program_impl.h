#pragma once

#include "artifact/materializer.h"
#include "core/cyclic_kv_cache.h"
#include "core/layout.h"
#include "ninfer/ops/linear.h"
#include "runtime/contract/transient_region.h"
#include "runtime/contract/types.h"
#include "targets/qwen4_exp/impl/runtime/instance.h"
#include "targets/qwen4_exp/impl/runtime/layouts.h"
#include "core/arena.h"
#include "targets/qwen4_exp/impl/runtime/program.h"
#include "targets/qwen4_exp/impl/runtime/sampling_state_impl.h"
#include "targets/qwen4_exp/impl/runtime/text_context.h"
#include "targets/qwen3_8_flash_next/impl/mtp_draft.h"
#include "targets/qwen3_8_flash_next/impl/dflash2_draft.h"
#include "targets/qwen3_8_flash_next/impl/speculative.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <sys/resource.h>
#include <utility>
#include <vector>

namespace ninfer::targets::qwen4_exp::detail::NINFER_QWEN4EXP_RUNTIME_NS {

inline constexpr std::uint32_t kGraphCaptureWarmSteps = 8;

namespace {

inline bool dflash2_phase_diag_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("NINFER_DFLASH2_PHASE_DIAG");
        return value != nullptr && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
}

inline void dflash2_event_create(cudaEvent_t& event) {
    if (event == nullptr) { CUDA_CHECK(cudaEventCreate(&event)); }
}

inline void dflash2_event_destroy(cudaEvent_t& event) noexcept {
    if (event != nullptr) {
        (void)cudaEventDestroy(event);
        event = nullptr;
    }
}

inline void dflash2_event_record(cudaEvent_t event, cudaStream_t stream) {
    if (event != nullptr) { CUDA_CHECK(cudaEventRecord(event, stream)); }
}

inline double dflash2_event_ms(cudaEvent_t begin, cudaEvent_t end) {
    if (begin == nullptr || end == nullptr) { return 0.0; }
    float ms = 0.0F;
    CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
    return static_cast<double>(ms);
}

inline void dflash2_phase_print(const Dflash2PhaseDiag& diag) {
    if (diag.rounds == 0) { return; }
    const double rounds = static_cast<double>(diag.rounds);
    std::fprintf(stderr,
                 "dflash2_phase avg_ms: propose=%.4f propose_host=%.4f verify=%.4f "
                 "commit=%.4f materialize=%.4f total=%.4f rounds=%llu tokens=%llu "
                 "tokens_per_round=%.3f\n",
                 diag.propose_ms / rounds, diag.propose_host_ms / rounds,
                 diag.verify_ms / rounds, diag.commit_ms / rounds,
                 diag.materialize_ms / rounds, diag.total_ms / rounds,
                 static_cast<unsigned long long>(diag.rounds),
                 static_cast<unsigned long long>(diag.tokens),
                 static_cast<double>(diag.tokens) / rounds);
    std::fflush(stderr);
}

inline void dflash2_phase_read_pending(Dflash2PhaseDiag& diag, std::uint64_t print_every) {
    if (!diag.pending) { return; }
    if (diag.pending_drafts) {
        diag.verify_ms += dflash2_event_ms(diag.verify_begin, diag.verify_end);
        diag.commit_ms += dflash2_event_ms(diag.commit_begin, diag.commit_end);
    }
    diag.materialize_ms += dflash2_event_ms(diag.materialize_begin, diag.materialize_end);
    diag.total_ms += dflash2_event_ms(diag.round_begin, diag.materialize_end);
    diag.tokens += diag.pending_tokens;
    diag.rounds += 1;
    diag.pending        = false;
    diag.pending_drafts = false;
    diag.pending_tokens = 0;
    if (print_every != 0 && diag.rounds % print_every == 0) { dflash2_phase_print(diag); }
}

} // namespace

ProgramImplCore::~ProgramImplCore() noexcept {
    for (std::uint32_t lane = 0; lane < plan_->max_concurrency; ++lane) { release_retained(lane); }
    if (dflash2_phase_diag_.enabled && dflash2_phase_diag_.rounds > 0) {
        dflash2_phase_print(dflash2_phase_diag_);
    }
    auto& diag = dflash2_phase_diag_;
    dflash2_event_destroy(diag.round_begin);
    dflash2_event_destroy(diag.propose_begin);
    dflash2_event_destroy(diag.propose_end);
    dflash2_event_destroy(diag.verify_begin);
    dflash2_event_destroy(diag.verify_end);
    dflash2_event_destroy(diag.commit_begin);
    dflash2_event_destroy(diag.commit_end);
    dflash2_event_destroy(diag.materialize_begin);
    dflash2_event_destroy(diag.materialize_end);
}

namespace {

class ScopedDevice {
public:
    explicit ScopedDevice(int device) {
        CUDA_CHECK(cudaGetDevice(&previous_));
        if (previous_ != device) { CUDA_CHECK(cudaSetDevice(device)); }
    }
    ~ScopedDevice() { (void)cudaSetDevice(previous_); }
    ScopedDevice(const ScopedDevice&)            = delete;
    ScopedDevice& operator=(const ScopedDevice&) = delete;

private:
    int previous_ = 0;
};

} // namespace

ProgramImplCore::ProgramImplCore(const std::array<const ModelView*, kMaximumDevices>& models,
                                 WeightsProfile weights_profile, std::unique_ptr<SequencePlanImpl> plan,
                                 ExecutionContext& execution, const EngineOptions& options)
    : weights_profile_(weights_profile), models_(models), execution_(execution), options_(options),
      plan_(std::move(plan)) {
    if (plan_ == nullptr) { throw std::logic_error("qwen4_exp program received an empty sequence plan"); }
    if (execution_.tp != plan_->tp) {
        throw std::invalid_argument("qwen4_exp program execution width does not match the sequence plan");
    }
    if (execution_.tp < 1 || execution_.tp > static_cast<int>(kMaximumDevices)) {
        throw std::invalid_argument("qwen4_exp program execution width is invalid");
    }
    for (int rank = 0; rank < execution_.tp; ++rank) {
        if (models_[static_cast<std::size_t>(rank)] == nullptr) {
            throw std::invalid_argument("qwen4_exp program model view is missing for an active rank");
        }
    }

    const bool mtp_enabled = options_.speculative.backend == SpeculativeBackend::Mtp &&
                             options_.speculative.draft_tokens > 0;
    namespace flash = ninfer::targets::qwen3_8_flash_next::detail;
    const bool dflash2_enabled = options_.speculative.backend == SpeculativeBackend::DFlash2 &&
                                 options_.speculative.draft_tokens > 0;
    std::uint32_t replay_width = 1;
    if (mtp_enabled) {
        mtp_draft_window_ = std::min<std::uint32_t>(
            options_.speculative.draft_tokens, flash::MtpConfig::maximum_draft_window);
        replay_width = mtp_draft_window_ + 1U;
    }
    if (dflash2_enabled) {
        dflash2_window_ = std::min<std::uint32_t>(
            options_.speculative.draft_tokens, flash::DFlash2Geometry::maximum_draft_window);
        replay_width = std::max(replay_width, dflash2_window_ + 1U);
    }

    for (int rank = 0; rank < execution_.tp; ++rank) {
        const auto slot = static_cast<std::size_t>(rank);
        const ScopedDevice scope(execution_.dev[slot]->device);
        states_[slot] = std::make_unique<TextState>(
            *execution_.dev[slot], *models_[slot],
            std::max<std::uint32_t>(plan_->kv_capacity, plan_->capacity),
            std::max<std::uint32_t>(plan_->prefill_chunk, 1), execution_.tp, rank, replay_width,
            plan_->resident_page_groups, plan_->host_mib, plan_->kv_cache);
        activation_arenas_[slot] =
            std::make_unique<WorkspaceArena>(std::max<std::size_t>(plan_->activation_capacity_bytes, 1));
        work_arenas_[slot] =
            std::make_unique<WorkspaceArena>(std::max<std::size_t>(plan_->workspace_capacity_bytes, 1));
        view_ptrs_[slot]       = models_[slot];
        state_ptrs_[slot]      = states_[slot].get();
        activation_ptrs_[slot] = activation_arenas_[slot].get();
        workspace_ptrs_[slot]  = work_arenas_[slot].get();
    }
    comms_ = std::make_unique<ops::CollectiveComms>(execution_);
    {
        const ScopedDevice scope(execution_.dev[0]->device);
        sampling_state_ = std::make_unique<DeviceSamplingState>(TextConfig::vocab);
    }
    trunk_ = std::make_unique<TextTrunk>(view_ptrs_, state_ptrs_, activation_ptrs_,
                                         workspace_ptrs_, execution_, *comms_);
    if (mtp_enabled) {
        const std::size_t sink_bytes = static_cast<std::size_t>(plan_->prefill_chunk) *
                                       static_cast<std::size_t>(TextConfig::residual_width) * 2;
        for (int rank = 0; rank < execution_.tp; ++rank) {
            residual_sinks_[static_cast<std::size_t>(rank)] = std::make_unique<DeviceBuffer>(sink_bytes);
            trunk_->set_residual_sink(rank, residual_sinks_[static_cast<std::size_t>(rank)]->p,
                                      sink_bytes);
        }
        mtp_draft_ = std::make_unique<ninfer::targets::qwen3_8_flash_next::detail::MtpDraft>(
            options_.artifact_path, execution_, *comms_);
        mtp_stats_.backend      = SpeculativeBackend::Mtp;
        mtp_stats_.enabled      = true;
        mtp_stats_.draft_window = mtp_draft_window_;
    } else if (options_.use_cuda_graph && !dflash2_enabled &&
               plan_->resident_page_groups >= plan_->main_page_groups) {
        // The host-tier QSA path inspects selected pages on the host and issues page-in copies per
        // group; neither is capturable. The active decode path is eager by construction.
        graph_ = std::make_unique<GraphDecodeController>(
            execution_, state_ptrs_, activation_ptrs_, workspace_ptrs_, execution_.tp);
    }
    if (dflash2_enabled) { setup_dflash2(); }
    if (dflash2_enabled && dflash2_phase_diag_enabled()) {
        const ScopedDevice diag_scope(execution_.dev[0]->device);
        auto& diag       = dflash2_phase_diag_;
        diag.enabled     = true;
        dflash2_event_create(diag.round_begin);
        dflash2_event_create(diag.propose_begin);
        dflash2_event_create(diag.propose_end);
        dflash2_event_create(diag.verify_begin);
        dflash2_event_create(diag.verify_end);
        dflash2_event_create(diag.commit_begin);
        dflash2_event_create(diag.commit_end);
        dflash2_event_create(diag.materialize_begin);
        dflash2_event_create(diag.materialize_end);
    }
    setup_prefix_cache();
    CUDA_CHECK(cudaSetDevice(execution_.dev[0]->device));
}

void ProgramImplCore::setup_prefix_cache() {
    prefix_index_ = std::make_unique<pc::PrefixIndex>(
        pc::PrefixIndexOptions{.device_snapshot_slots = plan_->max_concurrency + 1U},
        &prefix_sink_);
    const bool wants_host_tier = options_.prefix_cache.host_cache_mib > 0 ||
                                 options_.shared_host_tier != nullptr ||
                                 options_.create_shared_host_tier;
    if (!wants_host_tier) { return; }

    // One pinned slab block holds this rank's QSA K/V/index-K page for every QSA layer; one
    // snapshot slab holds the rank's continuation image. Ranks occupy disjoint slices, matching
    // the SharedHostTier geometry checked below.
    const auto cache = states_[0]->cache(0);
    const auto page_bytes = [](const Tensor& plane) {
        return static_cast<std::size_t>(plane.ne[0]) * static_cast<std::size_t>(plane.ne[1]) *
               static_cast<std::size_t>(plane.ne[2]) * sizeof(std::uint16_t);
    };
    prefix_block_rank_bytes_ = static_cast<std::size_t>(TextConfig::qsa_layers()) *
                               (page_bytes(cache.k_pages) + page_bytes(cache.v_pages) +
                                page_bytes(cache.index_k_pages));
    prefix_snapshot_rank_bytes_ =
        sizeof(state_transaction_detail::StateImageHeader) +
        state_transaction_detail::state_image_tensor_bytes(*states_[0]);
    if (prefix_block_rank_bytes_ == 0 || prefix_snapshot_rank_bytes_ == 0) {
        throw std::invalid_argument("qwen4_exp prefix cache has zero slab geometry");
    }
    const std::size_t tp = static_cast<std::size_t>(execution_.tp);
    const std::size_t block_slab_bytes = tp * prefix_block_rank_bytes_;
    const std::size_t snapshot_slab_bytes = tp * prefix_snapshot_rank_bytes_;

    if (options_.shared_host_tier != nullptr) {
        if (options_.shared_host_tier->tp() != static_cast<std::uint32_t>(execution_.tp) ||
            options_.shared_host_tier->block_slab_bytes() != block_slab_bytes ||
            options_.shared_host_tier->snapshot_slab_bytes() != snapshot_slab_bytes) {
            throw std::invalid_argument("EngineOptions.shared_host_tier geometry does not match qwen4_exp");
        }
        shared_tier_ = options_.shared_host_tier;
    } else {
        const std::size_t total_bytes =
            static_cast<std::size_t>(options_.prefix_cache.host_cache_mib) * 1024U * 1024U;
        const std::size_t block_budget  = (total_bytes * 8) / 10;
        const std::size_t snapshot_budget = total_bytes - block_budget;
        const std::size_t block_slabs = block_budget / block_slab_bytes;
        const std::size_t snapshot_slabs = snapshot_budget / snapshot_slab_bytes;
        if (block_slabs == 0 || snapshot_slabs == 0) {
            if (options_.create_shared_host_tier) {
                throw std::invalid_argument("prefix cache host budget is too small for one slab of each kind");
            }
            std::fprintf(stderr,
                         "[host-cache] requested %u MiB is too small for qwen4_exp slab geometry; "
                         "host tier disabled\n",
                         options_.prefix_cache.host_cache_mib);
            return;
        }
        shared_tier_ = SharedHostTier::create(SharedHostTier::Config{
            .host_bytes          = total_bytes,
            .block_slab_bytes    = block_slab_bytes,
            .snapshot_slab_bytes = snapshot_slab_bytes,
            .block_slabs         = block_slabs,
            .snapshot_slabs      = snapshot_slabs,
            .block_tokens        = static_cast<std::uint32_t>(pc::kBlockTokens),
            .tp                  = static_cast<std::uint32_t>(execution_.tp),
        });
    }
    prefix_host_allocator_ = shared_tier_.get();
    prefix_index_->set_host_allocator(prefix_host_allocator_);
    prefix_index_->set_shared_host_tier(shared_tier_.get());
    for (int rank = 0; rank < execution_.tp; ++rank) {
        const auto slot = static_cast<std::size_t>(rank);
        const ScopedDevice scope(execution_.dev[slot]->device);
        prefix_snapshot_staging_[slot] =
            std::make_unique<DeviceBuffer>(state_transaction_detail::state_image_tensor_bytes(
                *states_[slot]));
    }
}

void ProgramImplCore::setup_dflash2() {
    namespace flash = ninfer::targets::qwen3_8_flash_next::detail;
    if (options_.speculative_draft_artifact.empty()) {
        throw std::invalid_argument("--spec dflash2 requires --draft-model <path>");
    }
    if (execution_.tp > 2) {
        throw std::invalid_argument("DFlash2 supports tensor-parallel width one or two only");
    }
    constexpr std::int32_t kHidden = flash::DFlash2Geometry::hidden;
    constexpr std::int32_t kLayers = flash::DFlash2Geometry::layers;

    const ScopedDevice scope(execution_.dev[0]->device);
    dflash2_draft_ = std::make_unique<flash::DFlash2Draft>(
        options_.speculative_draft_artifact, flash::DFlash2Placement::Device);
    dflash2_materialized_ = std::make_unique<artifact::MaterializedArtifact>(
        artifact::materialize(dflash2_draft_->reader(), dflash2_draft_->plan(),
                              *execution_.dev[0]));
    dflash2_operands_ = std::make_unique<flash::DFlash2Operands>(
        flash::bind_dflash2_operands(*dflash2_draft_, *dflash2_materialized_, 0));
    // The target's token rows are replicated on every rank; the target's head is sharded at TP2
    // and reached through the collective in the head callback below.
    dflash2_operands_->embedding = models_[0]->embedding;

    // The companion's context ring: one cyclic layer per drafter layer, one lane per sequence.
    LayoutBuilder builder;
    const CyclicKVCacheLayout ring_layout = plan_cyclic_kv_cache(
        builder, static_cast<std::uint32_t>(kLayers), flash::DFlash2Geometry::window,
        flash::DFlash2Geometry::kv_heads, flash::DFlash2Geometry::head_dim,
        flash::DFlash2Geometry::lane_capacity);
    const std::size_t ring_bytes = builder.finish(256, "DFlash2 ring");
    dflash2_ring_backing_ = DeviceBuffer(ring_bytes);
    dflash2_ring_ = std::make_unique<CyclicKVCache>(
        DeviceSpan{dflash2_ring_backing_.p, dflash2_ring_backing_.bytes}, ring_layout);
    std::vector<CyclicKVCacheLayerView> ring;
    ring.reserve(static_cast<std::size_t>(kLayers));
    for (std::int32_t layer = 0; layer < kLayers; ++layer) {
        ring.push_back(dflash2_ring_->layer_view(static_cast<std::uint32_t>(layer)));
    }

    // Feature capture: the tap writes the mean of the four hyper-connection streams of each
    // tapped target layer; only the most recent ring window of one forward is kept.
    dflash2_tap_layers_.clear();
    for (const std::uint32_t layer : dflash2_draft_->target_layer_ids()) {
        dflash2_tap_layers_.push_back(static_cast<std::int32_t>(layer));
    }
    dflash2_feature_width_ = std::max<std::uint32_t>(
        8U, std::min<std::uint32_t>(plan_->prefill_chunk, flash::DFlash2Geometry::window));
    const std::size_t feature_elements = static_cast<std::size_t>(dflash2_tap_layers_.size()) *
                                         static_cast<std::size_t>(kHidden) *
                                         static_cast<std::size_t>(dflash2_feature_width_);
    dflash2_features_     = DeviceBuffer(feature_elements * sizeof(std::uint16_t));
    dflash2_positions_    = DeviceBuffer(static_cast<std::size_t>(dflash2_feature_width_) * 4);
    dflash2_counts_       = DeviceBuffer(4);
    dflash2_lanes_        = DeviceBuffer(4);
    dflash2_anchors_      = DeviceBuffer(4);
    dflash2_frontiers_    = DeviceBuffer(4);
    dflash2_valid_        = DeviceBuffer(4);
    dflash2_ids_          = DeviceBuffer(8 * 4);
    dflash2_block_positions_ = DeviceBuffer(8 * 4);
    dflash2_drafts_       = DeviceBuffer(7 * 4);
    dflash2_candidates_   = DeviceBuffer(16 * 7 * 4);
    dflash2_proposal_q_   = DeviceBuffer(16 * 7 * 4);
    dflash2_confidence_   = DeviceBuffer(7 * 4);
    dflash2_sampling_     = DeviceBuffer(sizeof(ops::SamplingConfig));

    // The target's head. At TP2 each rank projects its own vocabulary shard from a copy of the
    // block's final hidden and rank 0 gathers the full logits for the selector.
    const Weight& local_head = models_[0]->output_head;
    // The head callback's own planes: the rank-0 linear workspace and, at TP2, its vocabulary
    // shard output. The full-vocabulary logits plane is already counted by the drafter's tail.
    const std::size_t head_planes =
        static_cast<std::size_t>(TextConfig::vocab / execution_.tp) * 8 * sizeof(std::uint16_t);
    const std::size_t head_workspace =
        ops::linear_workspace_capacity_bytes(local_head.qtype, local_head.n, local_head.k,
                                             ops::LinearPolicy::A16Only, 1, 8) +
        head_planes;
    const std::size_t materialize_workspace = flash::DFlash2Drafter::materialize_workspace_bytes(
        1, static_cast<std::int32_t>(dflash2_feature_width_));
    const std::size_t propose_workspace = flash::DFlash2Drafter::propose_workspace_bytes(
        1, static_cast<std::int32_t>(flash::DFlash2Geometry::maximum_draft_window + 1),
        plan_->capacity, head_workspace);
    dflash2_work_ = std::make_unique<WorkspaceArena>(
        std::max(materialize_workspace, propose_workspace) + (1U << 20));
    if (execution_.tp > 1) {
        const Weight& peer_head = models_[1]->output_head;
        const std::size_t peer_head_workspace = ops::linear_workspace_capacity_bytes(
            peer_head.qtype, peer_head.n, peer_head.k, ops::LinearPolicy::A16Only, 1, 8);
        const std::size_t peer_planes =
            (static_cast<std::size_t>(kHidden) + static_cast<std::size_t>(peer_head.n) +
             static_cast<std::size_t>(TextConfig::vocab)) * 8 * 2;
        const ScopedDevice peer_device(execution_.dev[1]->device);
        dflash2_peer_work_ =
            std::make_unique<WorkspaceArena>(peer_head_workspace + peer_planes + (1U << 16));
    }

    flash::DFlash2Head head = [this](const Tensor& hidden, Tensor& logits, WorkspaceArena& work,
                                     cudaStream_t stream) {
        const std::int32_t columns = hidden.ne[1];
        if (execution_.tp == 1) {
            ops::linear(hidden, models_[0]->output_head, logits, ops::LinearPolicy::A16Only, work,
                        stream);
            return;
        }
        // Each rank projects its own vocabulary shard from a copy of the block's hidden; rank 0
        // then gathers the shards for the selector. Every join is stream-ordered on the rank
        // streams, so no host synchronization is required.
        const std::int32_t per_rank = TextConfig::vocab / execution_.tp;
        std::array<Tensor, kMaximumDevices> part{};
        part[0] = work.alloc(DType::BF16, {per_rank, columns});
        ops::linear(hidden, models_[0]->output_head, part[0], ops::LinearPolicy::A16Only, work,
                    stream);
        auto peer_scope            = dflash2_peer_work_->scope();
        Tensor peer_hidden         = dflash2_peer_work_->alloc(DType::BF16, {hidden.ne[0], columns});
        part[1]                    = dflash2_peer_work_->alloc(DType::BF16, {per_rank, columns});
        const std::int32_t vocab   = static_cast<std::int32_t>(TextConfig::vocab);
        Tensor peer_destination    = dflash2_peer_work_->alloc(DType::BF16, {1, vocab});
        {
            std::array<Tensor, kMaximumDevices> destination{};
            destination[1] = peer_hidden;
            ops::broadcast_rank0(hidden, destination, execution_, *comms_);
        }
        {
            const ScopedDevice peer_device(execution_.dev[1]->device);
            ops::linear(peer_hidden, models_[1]->output_head, part[1], ops::LinearPolicy::A16Only,
                        *dflash2_peer_work_, states_[1]->stream());
        }
        // The proposal logits are consumed on rank 0 only. Gather one vocabulary column at a time
        // through the established row gather (rank 0's head does the same at TP2).
        const std::size_t element = sizeof(std::uint16_t);
        for (std::int32_t column = 0; column < columns; ++column) {
            std::array<Tensor, kMaximumDevices> destination{};
            std::array<Tensor, kMaximumDevices> source{};
            destination[0] =
                Tensor(static_cast<std::byte*>(logits.data) + static_cast<std::size_t>(column) * vocab * element,
                       DType::BF16, {1, vocab});
            destination[1] = peer_destination;
            source[0] =
                Tensor(static_cast<std::byte*>(part[0].data) + static_cast<std::size_t>(column) * per_rank * element,
                       DType::BF16, {1, per_rank});
            source[1] =
                Tensor(static_cast<std::byte*>(part[1].data) + static_cast<std::size_t>(column) * per_rank * element,
                       DType::BF16, {1, per_rank});
            ops::allgather_rows(destination, source, execution_, *comms_);
        }
    };

    dflash2_drafter_ = std::make_unique<flash::DFlash2Drafter>(
        *dflash2_operands_, static_cast<std::int32_t>(dflash2_draft_->vocab()),
        static_cast<std::int32_t>(dflash2_draft_->vocab()), std::move(ring), plan_->capacity,
        std::move(head));

    ops::SamplingConfig sampling{};
    sampling.temperature = 0.0F;
    dflash2_sampling_.copy_from_host(&sampling, sizeof(sampling));
    const std::int32_t lane = 0;
    const std::int32_t count = 0;
    dflash2_lanes_.copy_from_host(&lane, sizeof(lane));
    dflash2_counts_.copy_from_host(&count, sizeof(count));

    trunk_->set_feature_tap(dflash2_tap_layers_, dflash2_features_.p, dflash2_features_.bytes,
                            flash::DFlash2Geometry::window);
    dflash2_stats_.backend      = SpeculativeBackend::DFlash2;
    dflash2_stats_.enabled      = true;
    dflash2_stats_.draft_window = dflash2_window_;
}

runtime::RequestPlanSummary ProgramImplCore::make_summary(std::uint32_t prompt_tokens,
                                                           std::uint32_t requested_output_tokens,
                                                           std::size_t transient_bytes) const {
    runtime::RequestPlanSummary summary;
    summary.prompt_tokens              = prompt_tokens;
    summary.reusable_prompt_tokens     = 0;
    summary.requested_output_tokens    = requested_output_tokens;
    summary.effective_output_tokens    = requested_output_tokens;
    summary.effective_limit_reason     = FinishReason::OutputLimit;
    summary.transient_bytes            = transient_bytes;
    summary.transient_alignment        = 1;
    summary.admission.active_lanes     = 1;
    summary.admission.main_kv_pages    = page_groups_for(prompt_tokens);
    const std::uint64_t prefill_units =
        1ULL + (static_cast<std::uint64_t>(prompt_tokens) - 1ULL) / plan_->prefill_chunk;
    const std::uint64_t decode_units =
        requested_output_tokens == 0 ? 0ULL : requested_output_tokens - 1ULL;
    summary.service_work_quanta = prefill_units + decode_units;
    return summary;
}

std::uint32_t ProgramImplCore::page_groups_for(std::uint32_t tokens) const noexcept {
    return (tokens + Variant::kv_page_tokens - 1) / Variant::kv_page_tokens;
}

void ProgramImplCore::clear_lane(std::uint32_t lane) noexcept {
    const GenerationTimings timings = lanes_[lane].timings;
    lanes_[lane]                    = LaneState{};
    lanes_[lane].timings            = timings;
}

void ProgramImplCore::capture_aligned_state(std::uint32_t lane, std::uint32_t frontier) {
    if (prefix_index_ == nullptr || shared_tier_ == nullptr || frontier < pc::kBlockTokens ||
        frontier % pc::kBlockTokens != 0) {
        return;
    }
    lanes_[lane].capture_frontier = frontier;
    try {
        for (int rank = 0; rank < execution_.tp; ++rank) {
            const auto slot = static_cast<std::size_t>(rank);
            const ScopedDevice scope(execution_.dev[slot]->device);
            std::size_t cursor = 0;
            prefix_snapshot_headers_[slot] = state_transaction_detail::capture_state_image(
                *states_[slot], static_cast<std::byte*>(prefix_snapshot_staging_[slot]->p), cursor,
                prefix_snapshot_staging_[slot]->bytes, states_[slot]->stream());
        }
    } catch (...) {
        lanes_[lane].capture_frontier = 0;
    }
}

void ProgramImplCore::release_retained(std::uint32_t lane) noexcept {
    RetainedPrefix& retained = retained_[lane];
    if (!retained.valid) { return; }
    if (retained.manifest_id != 0 && shared_tier_ != nullptr) {
        (void)shared_tier_->release_manifest(retained.manifest_id);
    }
    retained = RetainedPrefix{};
}

void ProgramImplCore::publish_prefix(std::uint32_t lane) noexcept {
    try {
        LaneState& state = lanes_[lane];
        if (prefix_index_ == nullptr || shared_tier_ == nullptr ||
            state.capture_frontier < pc::kBlockTokens || state.block_hashes.empty()) {
            return;
        }
        const std::size_t blocks = state.capture_frontier / pc::kBlockTokens;
        if (blocks > state.block_hashes.size() ||
            blocks * pc::kBlockTokens > state.context.prompt_tokens.size()) {
            return;
        }
        const pc::SlotId slot = prefix_index_->device_snapshot_slots_free() != 0
                                    ? prefix_index_->reserve_snapshot_slot(state.capture_frontier)
                                    : pc::kInvalidSlot;
        const auto published = commit_prefix_blocks(
            *prefix_index_, std::span<const std::uint64_t>(state.block_hashes.data(), blocks),
            std::span<const TokenId>(state.context.prompt_tokens.data(), blocks * pc::kBlockTokens),
            slot);
        if (published.snapshot == pc::kInvalidSnapshot) { return; }
        const std::uint32_t generation = prefix_index_->snapshot_generation(published.snapshot);
        for (std::size_t block = 0; block < published.block_nodes.size(); ++block) {
            const auto write = prefix_index_->begin_host_write(published.block_nodes[block]);
            if (write.page == pc::kInvalidHostPage) { continue; }
            std::byte* base =
                static_cast<std::byte*>(prefix_host_allocator_->data(write.page));
            for (int rank = 0; rank < execution_.tp; ++rank) {
                const auto r = static_cast<std::size_t>(rank);
                const ScopedDevice scope(execution_.dev[r]->device);
                std::byte* dst = base + r * prefix_block_rank_bytes_;
                for (int qsa = 0; qsa < TextConfig::qsa_layers(); ++qsa) {
                    const ops::QsaCacheView cache = states_[r]->cache(qsa);
                    require_device_identity_qsa_cache(cache);
                    const auto page_bytes = [](const Tensor& plane) {
                        return static_cast<std::size_t>(plane.ne[0]) *
                               static_cast<std::size_t>(plane.ne[1]) *
                               static_cast<std::size_t>(plane.ne[2]) * sizeof(std::uint16_t);
                    };
                    const std::size_t k_bytes = page_bytes(cache.k_pages);
                    const std::size_t v_bytes = page_bytes(cache.v_pages);
                    const std::size_t index_bytes = page_bytes(cache.index_k_pages);
                    const cudaStream_t stream = states_[r]->stream();
                    const auto* src = static_cast<const std::byte*>(cache.k_pages.data) +
                                      block * k_bytes;
                    CUDA_CHECK(cudaMemcpyAsync(dst, src, k_bytes, cudaMemcpyDeviceToHost, stream));
                    dst += k_bytes;
                    src = static_cast<const std::byte*>(cache.v_pages.data) + block * v_bytes;
                    CUDA_CHECK(cudaMemcpyAsync(dst, src, v_bytes, cudaMemcpyDeviceToHost, stream));
                    dst += v_bytes;
                    src = static_cast<const std::byte*>(cache.index_k_pages.data) +
                          block * index_bytes;
                    CUDA_CHECK(cudaMemcpyAsync(dst, src, index_bytes, cudaMemcpyDeviceToHost, stream));
                    dst += index_bytes;
                }
            }
            for (int rank = 0; rank < execution_.tp; ++rank) {
                const ScopedDevice scope(execution_.dev[static_cast<std::size_t>(rank)]->device);
                CUDA_CHECK(cudaStreamSynchronize(states_[static_cast<std::size_t>(rank)]->stream()));
            }
            prefix_index_->finish_host_write(published.block_nodes[block], true);
        }
        const auto image = prefix_index_->begin_snapshot_write(published.snapshot);
        if (image.page != pc::kInvalidHostPage) {
            std::byte* base = static_cast<std::byte*>(prefix_host_allocator_->data(image.page));
            for (int rank = 0; rank < execution_.tp; ++rank) {
                const auto r = static_cast<std::size_t>(rank);
                std::byte* rank_base = base + r * prefix_snapshot_rank_bytes_;
                std::memcpy(rank_base, &prefix_snapshot_headers_[r],
                            sizeof(state_transaction_detail::StateImageHeader));
                const ScopedDevice scope(execution_.dev[r]->device);
                CUDA_CHECK(cudaMemcpyAsync(
                    rank_base + sizeof(state_transaction_detail::StateImageHeader),
                    prefix_snapshot_staging_[r]->p, prefix_snapshot_staging_[r]->bytes,
                    cudaMemcpyDeviceToHost, states_[r]->stream()));
            }
            for (int rank = 0; rank < execution_.tp; ++rank) {
                const ScopedDevice scope(execution_.dev[static_cast<std::size_t>(rank)]->device);
                CUDA_CHECK(cudaStreamSynchronize(states_[static_cast<std::size_t>(rank)]->stream()));
            }
            prefix_index_->finish_snapshot_write(published.snapshot, true);
            const std::uint64_t manifest = prefix_index_->publish_snapshot_manifest(
                published.snapshot, shared_tier_owner_, static_cast<std::uint32_t>(execution_.tp),
                generation);
            release_retained(lane);
            RetainedPrefix& retained = retained_[lane];
            retained.valid     = true;
            retained.frontier  = published.frontier;
            retained.snapshot  = published.snapshot;
            retained.generation = generation;
            retained.manifest_id = manifest;
            retained.hashes.assign(state.block_hashes.begin(),
                                   state.block_hashes.begin() + static_cast<std::ptrdiff_t>(blocks));
        }
    } catch (...) {
      // Publication is a best-effort cache side effect; it must never change request semantics.
    }
}

bool ProgramImplCore::restore_prefix(std::uint32_t lane, const PreparedPromptData& prompt,
                                     std::uint32_t reuse_base, std::uint64_t manifest_id) {
    if (reuse_base == 0 || reuse_base % pc::kBlockTokens != 0 || manifest_id == 0 ||
        shared_tier_ == nullptr || prefix_host_allocator_ == nullptr ||
        reuse_base >= prompt.token_ids.size()) {
        return false;
    }
    const std::size_t blocks = reuse_base / pc::kBlockTokens;
    if (blocks > prompt.block_hashes.size()) { return false; }
    ManifestLease lease(*shared_tier_, manifest_id);
    if (!lease.held()) { return false; }
    const auto hashes = std::span<const std::uint64_t>(prompt.block_hashes).first(blocks);
    const auto view = shared_tier_->match(static_cast<std::uint32_t>(execution_.tp), hashes,
                                          reuse_base);
    if (!view.has_value() || view->id != manifest_id || view->frontier != reuse_base ||
        view->hashes != std::vector<std::uint64_t>(hashes.begin(), hashes.end()) ||
        view->block_pages.size() != blocks || view->state_page == pc::kInvalidHostPage) {
        return false;
    }

    const auto page_bytes = [](const Tensor& plane) {
        return static_cast<std::size_t>(plane.ne[0]) * static_cast<std::size_t>(plane.ne[1]) *
               static_cast<std::size_t>(plane.ne[2]) * sizeof(std::uint16_t);
    };
    try {
        // Check the continuation frontier before touching device state: a manifest whose image was
        // captured at a different position cannot be replayed as this request's prefix.
        using Header = state_transaction_detail::StateImageHeader;
        for (int rank = 0; rank < execution_.tp; ++rank) {
            const auto r = static_cast<std::size_t>(rank);
            Header header{};
            const std::byte* rank_base =
                static_cast<const std::byte*>(prefix_host_allocator_->data(view->state_page)) +
                r * prefix_snapshot_rank_bytes_;
            std::memcpy(&header, rank_base, sizeof(header));
            if (header.position != reuse_base) { return false; }
        }

        for (int rank = 0; rank < execution_.tp; ++rank) {
            const auto r = static_cast<std::size_t>(rank);
            states_[r]->reset();
        }

        for (std::size_t block = 0; block < blocks; ++block) {
            const std::byte* slab =
                static_cast<const std::byte*>(prefix_host_allocator_->data(view->block_pages[block]));
            for (int rank = 0; rank < execution_.tp; ++rank) {
                const auto r = static_cast<std::size_t>(rank);
                const ScopedDevice scope(execution_.dev[r]->device);
                const cudaStream_t stream = states_[r]->stream();
                const std::byte* src = slab + r * prefix_block_rank_bytes_;
                for (int qsa = 0; qsa < TextConfig::qsa_layers(); ++qsa) {
                    const ops::QsaCacheView cache = states_[r]->cache(qsa);
                    require_device_identity_qsa_cache(cache);
                    const std::size_t k_bytes = page_bytes(cache.k_pages);
                    const std::size_t v_bytes = page_bytes(cache.v_pages);
                    const std::size_t index_bytes = page_bytes(cache.index_k_pages);
                    CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(cache.k_pages.data) +
                                                   block * k_bytes,
                                               src, k_bytes, cudaMemcpyHostToDevice, stream));
                    src += k_bytes;
                    CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(cache.v_pages.data) +
                                                   block * v_bytes,
                                               src, v_bytes, cudaMemcpyHostToDevice, stream));
                    src += v_bytes;
                    CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(cache.index_k_pages.data) +
                                                   block * index_bytes,
                                               src, index_bytes, cudaMemcpyHostToDevice, stream));
                    src += index_bytes;
                }
            }
        }

        for (int rank = 0; rank < execution_.tp; ++rank) {
            const auto r = static_cast<std::size_t>(rank);
            const std::size_t image_bytes =
                static_cast<std::size_t>(prefix_snapshot_staging_[r]->bytes);
            const ScopedDevice scope(execution_.dev[r]->device);
            const cudaStream_t stream = states_[r]->stream();
            const std::byte* rank_base =
                static_cast<const std::byte*>(prefix_host_allocator_->data(view->state_page)) +
                r * prefix_snapshot_rank_bytes_;
            Header header{};
            std::memcpy(&header, rank_base, sizeof(header));
            states_[r]->rewind_scalars(header.position, header.previous, header.current);
            CUDA_CHECK(cudaMemcpyAsync(prefix_snapshot_staging_[r]->p,
                                       rank_base + sizeof(Header), image_bytes,
                                       cudaMemcpyHostToDevice, stream));
            std::size_t cursor = 0;
            state_transaction_detail::restore_state_image(
                *states_[r], static_cast<std::byte*>(prefix_snapshot_staging_[r]->p), cursor,
                image_bytes, stream);
        }
        for (int rank = 0; rank < execution_.tp; ++rank) {
            const ScopedDevice scope(execution_.dev[static_cast<std::size_t>(rank)]->device);
            CUDA_CHECK(cudaStreamSynchronize(states_[static_cast<std::size_t>(rank)]->stream()));
        }
        LaneState& state = lanes_[lane];
        state.reuse      = PrefixReusePath::BlockSnapshot;
        state.reuse_base = reuse_base;
        state.manifest_id = manifest_id;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

void ProgramImplCore::prefill_chunk(LaneState& state, std::uint32_t begin, std::uint32_t count,
                                    const ops::SamplingConfig* sampling,
                                    runtime::GrammarMask grammar_mask) {
    const std::span<const TokenId> chunk{state.context.prompt_tokens.data() + begin, count};
    const std::uint32_t base = states_[0]->next_position();
    last_stage_capture() = &logits_capture_;
    const TokenId sampled = trunk_->prefill(chunk, sampling, grammar_mask);
    if (begin + count == state.context.prompt_tokens.size()) {
        state.context.next_input = sampled;
    }
    if (dflash2_drafter_ != nullptr) {
        const std::uint32_t captured = std::min<std::uint32_t>(
            count, ninfer::targets::qwen3_8_flash_next::detail::DFlash2Geometry::window);
        dflash2_capture_committed(base + count - captured, static_cast<std::int32_t>(captured));
    }
}

void ProgramImplCore::reset_sampling_state() {
    const ScopedDevice scope(execution_.dev[0]->device);
    sampling_state_->reset(states_[0]->stream());
}

namespace {

[[nodiscard]] inline bool sampling_needs_sample(const ops::SamplingConfig& config) noexcept {
    // sample() consumes BF16 logits, and its contract treats temperature <= 0 as a penalty-free
    // argmax. A greedy row therefore stays on the FP16 argmax path so it is bit-identical to the
    // speculative verify span and to the pre-sampling behavior; penalties only act when sampling.
    return config.temperature > 0.0f;
}

} // namespace

const ops::SamplingConfig*
ProgramImplCore::publish_sampling(const ops::SamplingConfig& config) {
    const ScopedDevice scope(execution_.dev[0]->device);
    return sampling_state_->publish(config, states_[0]->stream());
}

RequestBasePlan ProgramImplCore::plan_request_base(const PreparedPrompt& prompt,
                                                    const runtime::ResolvedExecutionOptions& options) {
    const PreparedPromptData& data = PreparedPromptAccess::view(prompt);
    const std::uint32_t prompt_tokens = static_cast<std::uint32_t>(data.token_ids.size());
    if (prompt_tokens == 0) {
        throw std::invalid_argument("qwen4_exp request has no prompt tokens");
    }
    if (prompt_tokens > plan_->capacity) {
        throw std::invalid_argument("qwen4_exp request prompt exceeds the finalized capacity");
    }
    for (const TokenId token : data.token_ids) {
        if (token >= static_cast<TokenId>(TextConfig::vocab)) {
            throw std::invalid_argument("qwen4_exp request contains a token outside the vocabulary");
        }
    }
    if (prompt_tokens + options.requested_output_tokens > plan_->capacity) {
        throw std::invalid_argument("qwen4_exp request reservation exceeds the finalized capacity");
    }

    RequestBasePlanImpl impl{
        .summary  = make_summary(prompt_tokens, options.requested_output_tokens,
                                 plan_->request_transient_capacity_bytes),
        .sampling = translate_sampling(options.sampling),
    };

    // Content-addressed host-prefix consumption. The local index verifies exact tokens along the
    // matched block path; only a host-resident snapshot may supply continuation state because the
    // F1 publisher never wrote the index's device snapshot slots. The shared manifest is the sole
    // backing store for both the KV blocks and the state image.
    if (options.allow_prefix_reuse && prefix_index_ != nullptr && shared_tier_ != nullptr &&
        !data.block_hashes.empty()) {
        const pc::PrefixMatch matched = prefix_index_->match(
            data.token_ids, data.block_hashes, std::span<const std::uint64_t>{});
        std::uint32_t frontier = matched.best_host_frontier;
        const pc::Snapshot* snapshot =
            matched.best_host == pc::kInvalidSnapshot ? nullptr : prefix_index_->snapshot(matched.best_host);
        const std::uint32_t alignment =
            std::lcm(plan_->prefill_chunk, static_cast<std::uint32_t>(pc::kBlockTokens));
        if (snapshot != nullptr && snapshot->live && snapshot->tail_len == 0 &&
            snapshot->frontier == frontier && frontier > 0 && frontier < prompt_tokens &&
            matched.matched_blocks >= frontier / pc::kBlockTokens) {
            frontier = frontier / alignment * alignment;
        } else {
            frontier = 0;
        }
        if (frontier > 0) {
            const std::size_t blocks = frontier / pc::kBlockTokens;
            const auto hashes = std::span<const std::uint64_t>(data.block_hashes).first(blocks);
            const auto manifest = shared_tier_->match(
                static_cast<std::uint32_t>(execution_.tp), hashes, frontier);
            if (manifest.has_value() && manifest->id != 0 && manifest->frontier == frontier &&
                manifest->hashes == std::vector<std::uint64_t>(hashes.begin(), hashes.end()) &&
                manifest->block_pages.size() == blocks &&
                manifest->state_page != pc::kInvalidHostPage) {
                impl.reuse          = PrefixReusePath::BlockSnapshot;
                impl.reuse_base     = frontier;
                impl.manifest_id    = manifest->id;
                impl.summary.reusable_prompt_tokens = frontier;
                const std::uint64_t prefill_units =
                    1ULL + (static_cast<std::uint64_t>(prompt_tokens) - frontier - 1ULL) /
                               plan_->prefill_chunk;
                impl.summary.service_work_quanta =
                    prefill_units + (options.requested_output_tokens == 0
                                         ? 0ULL
                                         : static_cast<std::uint64_t>(options.requested_output_tokens) - 1ULL);
            }
        }
    }
    return RequestBasePlan(std::make_unique<RequestBasePlanImpl>(std::move(impl)));
}

RequestPlan ProgramImplCore::plan_request_for_lane(std::uint32_t lane,
                                                    const PreparedPrompt& prompt,
                                                    const RequestBasePlan& base) {
    if (lane >= plan_->max_concurrency) {
        throw std::invalid_argument("qwen4_exp request lane is outside the finalized concurrency");
    }
    const PreparedPromptData& data = PreparedPromptAccess::view(prompt);
    if (data.token_ids.size() != base.summary().prompt_tokens) {
        throw std::logic_error("qwen4_exp lane plan does not match its base plan");
    }

    const RequestBasePlanImpl& from = *base.impl_;
    return RequestPlan(std::make_unique<RequestPlanImpl>(RequestPlanImpl{
        .summary     = base.summary(),
        .sampling    = from.sampling,
        .reuse       = from.reuse,
        .reuse_base  = from.reuse_base,
        .manifest_id = from.manifest_id,
    }));
}

bool ProgramImplCore::can_admit_lane(std::uint32_t lane, const RequestPlan& plan) const noexcept {
    if (lane >= plan_->max_concurrency) { return false; }
    if (lanes_[lane].active) { return false; }
    const runtime::RequestPlanSummary& summary = plan.summary();
    if (summary.admission.active_lanes > plan_->max_concurrency) { return false; }
    if (summary.admission.main_kv_pages > plan_->main_page_groups) { return false; }
    return true;
}

bool ProgramImplCore::can_admit_lane_after_retained_eviction(
    std::uint32_t lane, const RequestPlan& plan) const noexcept {
    // Retained prefixes live in pinned host memory; evicting one frees a manifest reference and
    // its lane metadata but no device KV, so admission cannot improve beyond the plain check.
    return can_admit_lane(lane, plan);
}

runtime::AdmissionResources ProgramImplCore::admission_capacity() const noexcept {
    return runtime::AdmissionResources{
        .active_lanes  = plan_->max_concurrency,
        .main_kv_pages = plan_->main_page_groups,
    };
}

runtime::AdmissionResources ProgramImplCore::admission_cache_residue() const noexcept {
    return {};
}

runtime::PrefillStepResult ProgramImplCore::start_prefill_lane(std::uint32_t lane,
                                                                PreparedPrompt&& prompt,
                                                                RequestPlan&& plan,
                                                                runtime::TransientRegion transient,
                                                                runtime::GrammarMask grammar_mask) {
    if (lane >= plan_->max_concurrency) {
        throw std::invalid_argument("qwen4_exp prefill lane is outside the finalized concurrency");
    }
    if (lanes_[lane].active) {
        throw std::logic_error("qwen4_exp prefill lane is already active");
    }

    PreparedPromptData data = PreparedPromptAccess::take(std::move(prompt));
    if (data.token_ids.empty()) {
        throw std::logic_error("qwen4_exp prefill received no prompt tokens");
    }

    for (const LaneState& other : lanes_) {
        if (&other != &lanes_[lane] && other.active) {
            throw std::logic_error("qwen4_exp text state serves one active lane");
        }
    }

    for (int rank = 0; rank < execution_.tp; ++rank) {
        states_[static_cast<std::size_t>(rank)]->reset();
    }
    reset_sampling_state();
    const ops::SamplingConfig* request_sampling =
        sampling_needs_sample(plan.impl_->sampling) ? publish_sampling(plan.impl_->sampling) : nullptr;
    if (graph_ != nullptr && !graph_->ready() && !grammar_mask.active() &&
        graph_warm_steps_ >= kGraphCaptureWarmSteps) {
        for (int rank = 0; rank < execution_.tp; ++rank) {
            const auto& model = *models_[static_cast<std::size_t>(rank)];
            for (std::size_t layer = 0; layer < model.loaded_layers; ++layer) {
                const auto& moe = model.layers[layer].post_mixer;
                Variant::freeze_expert_residency(moe);
                Variant::set_expert_graph_mode(moe, true);
            }
        }
        const TokenId capture_token = static_cast<TokenId>(data.token_ids.front());
        try {
            graph_->capture(capture_token,
                            [&] { trunk_->decode(capture_token, request_sampling); });
        } catch (const std::exception&) {
            graph_.reset();
        }
    }
    std::vector<TokenId>& tokens = data.token_ids;
    const std::uint32_t planned_base =
        plan.impl_->reuse == PrefixReusePath::BlockSnapshot ? plan.impl_->reuse_base : 0U;
    const bool restored = planned_base != 0 &&
                          restore_prefix(lane, data, planned_base, plan.impl_->manifest_id);
    const std::uint32_t base = restored ? planned_base : 0U;
    if (!restored && planned_base != 0) {
        for (int rank = 0; rank < execution_.tp; ++rank) {
            states_[static_cast<std::size_t>(rank)]->reset();
        }
    }
    const std::uint32_t chunk = std::min(plan_->prefill_chunk,
                                         static_cast<std::uint32_t>(tokens.size()) - base);
    const auto prefill_start = std::chrono::steady_clock::now();
    const std::uint32_t prefill_base = states_[0]->next_position();
    const bool final_chunk =
        base + chunk == static_cast<std::uint32_t>(tokens.size());
    last_stage_capture() = &logits_capture_;
    const TokenId sampled = trunk_->prefill(
        std::span<const TokenId>{tokens.data() + base, chunk},
        final_chunk ? request_sampling : nullptr, grammar_mask);
    const double prefill_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - prefill_start).count();
    if (dflash2_drafter_ != nullptr) {
        const std::uint32_t captured = std::min<std::uint32_t>(
            chunk, ninfer::targets::qwen3_8_flash_next::detail::DFlash2Geometry::window);
        dflash2_capture_committed(prefill_base + chunk - captured,
                                  static_cast<std::int32_t>(captured));
    }

    LaneState& state = lanes_[lane];
    state.timings    = GenerationTimings{};
    state.active     = true;
    state.transient  = std::move(transient);
    state.sampling   = plan.impl_->sampling;
    state.reuse      = restored ? PrefixReusePath::BlockSnapshot : PrefixReusePath::FullReset;
    state.reuse_base = base;
    state.manifest_id = restored ? plan.impl_->manifest_id : 0;
    state.context.prompt_tokens = std::move(tokens);
    state.block_hashes          = std::move(data.block_hashes);
    state.context.processed_prompt_tokens = base + chunk;
    capture_aligned_state(lane, base + chunk);
    state.timings.prefill_seconds += prefill_seconds;
    state.context.decode_ready = state.context.processed_prompt_tokens >=
                                 static_cast<std::uint32_t>(state.context.prompt_tokens.size());
    if (state.context.decode_ready) {
        state.context.next_input   = sampled;
        last_prefill_tokens_       = state.context.prompt_tokens.size();
        last_prefill_seconds_      = state.timings.prefill_seconds;
    }

    runtime::PrefillStepResult result;
    result.summary.prompt_tokens          = static_cast<std::uint32_t>(state.context.prompt_tokens.size());
    result.summary.reused_prompt_tokens   = base;
    result.summary.prefix_reuse_path      = state.reuse;
    result.summary.prefix_reuse_reason    = restored ? PrefixReuseReason::ReusedBlockSnapshot
                                                   : PrefixReuseReason::None;
    result.round.tokens = state.context.decode_ready
                              ? std::span<const TokenId>{&state.context.next_input, 1}
                              : std::span<const TokenId>{};
    result.processed_prompt_tokens        = chunk;
    result.complete                       = state.context.decode_ready;
    return result;
}

runtime::PrefillStepResult ProgramImplCore::advance_prefill_lane(std::uint32_t lane,
                                                                 runtime::GrammarMask grammar_mask) {
    if (lane >= plan_->max_concurrency) {
        throw std::invalid_argument("qwen4_exp prefill lane is outside the finalized concurrency");
    }
    LaneState& state = lanes_[lane];
    if (!state.active || state.context.decode_ready) {
        throw std::logic_error("qwen4_exp advance prefill lane has invalid state");
    }

    const std::uint32_t remaining =
        static_cast<std::uint32_t>(state.context.prompt_tokens.size()) - state.context.processed_prompt_tokens;
    const std::uint32_t chunk = std::min(plan_->prefill_chunk, remaining);
    const bool final_chunk =
        state.context.processed_prompt_tokens + chunk ==
        static_cast<std::uint32_t>(state.context.prompt_tokens.size());
    const ops::SamplingConfig* sampling =
        (final_chunk && sampling_needs_sample(state.sampling)) ? publish_sampling(state.sampling)
                                                               : nullptr;
    const auto prefill_start = std::chrono::steady_clock::now();
    prefill_chunk(state, state.context.processed_prompt_tokens, chunk, sampling,
                  std::move(grammar_mask));
    state.timings.prefill_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - prefill_start).count();
    state.context.processed_prompt_tokens += chunk;
    capture_aligned_state(lane, state.context.processed_prompt_tokens);
    state.context.decode_ready = state.context.processed_prompt_tokens >=
                                 static_cast<std::uint32_t>(state.context.prompt_tokens.size());
    if (state.context.decode_ready) {
        last_prefill_tokens_  = state.context.prompt_tokens.size();
        last_prefill_seconds_ = state.timings.prefill_seconds;
    }

    runtime::PrefillStepResult result;
    result.summary.prompt_tokens          = static_cast<std::uint32_t>(state.context.prompt_tokens.size());
    result.summary.reused_prompt_tokens   = state.reuse_base;
    result.summary.prefix_reuse_path      = state.reuse;
    result.summary.prefix_reuse_reason    = state.reuse == PrefixReusePath::BlockSnapshot
                                                ? PrefixReuseReason::ReusedBlockSnapshot
                                                : PrefixReuseReason::None;
    result.round.tokens = state.context.decode_ready
                              ? std::span<const TokenId>{&state.context.next_input, 1}
                              : std::span<const TokenId>{};
    result.processed_prompt_tokens        = chunk;
    result.complete                       = state.context.decode_ready;
    return result;
}

void ProgramImplCore::dflash2_capture_committed(std::uint32_t start_position, std::int32_t count) {
    if (count <= 0) { return; }
    namespace flash = ninfer::targets::qwen3_8_flash_next::detail;
    if (static_cast<std::uint32_t>(count) > dflash2_feature_width_) {
        throw std::logic_error("DFlash2 committed feature width exceeds the capture buffer");
    }
    const ScopedDevice scope(execution_.dev[0]->device);
    cudaStream_t stream = states_[0]->stream();
    // The tap and the target forward that produced these features run on this non-blocking
    // stream; drain it before reading the feature buffer through the small host control copies.
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<std::int32_t> positions(static_cast<std::size_t>(count));
    for (std::int32_t index = 0; index < count; ++index) {
        positions[static_cast<std::size_t>(index)] =
            static_cast<std::int32_t>(start_position + static_cast<std::uint32_t>(index));
    }
    dflash2_positions_.copy_from_host(positions.data(),
                                      static_cast<std::size_t>(count) * sizeof(std::int32_t));
    dflash2_counts_.copy_from_host(&count, sizeof(count));
    flash::DFlash2ContextCall call{};
    call.features  = Tensor(dflash2_features_.p, DType::BF16,
                            {flash::DFlash2Geometry::feature_rows, count});
    call.positions = Tensor(dflash2_positions_.p, DType::I32, {count, 1});
    call.counts    = Tensor(dflash2_counts_.p, DType::I32, {1});
    call.lanes     = Tensor(dflash2_lanes_.p, DType::I32, {1});
    call.min_count = static_cast<std::uint32_t>(count);
    call.max_count = static_cast<std::uint32_t>(count);
    auto work_scope = dflash2_work_->scope();
    if (dflash2_phase_diag_.enabled && dflash2_phase_diag_.in_decode) {
        dflash2_event_record(dflash2_phase_diag_.materialize_begin, stream);
    }
    dflash2_drafter_->materialize(call, *dflash2_work_, stream);
    if (dflash2_phase_diag_.enabled && dflash2_phase_diag_.in_decode) {
        dflash2_event_record(dflash2_phase_diag_.materialize_end, stream);
    }
}

TokenId ProgramImplCore::decode_dflash2(LaneState& state, const runtime::RoundBudget& budget,
                                        std::vector<TokenId>& committed) {
    namespace flash = ninfer::targets::qwen3_8_flash_next::detail;
    committed.clear();
    const ScopedDevice scope(execution_.dev[0]->device);
    cudaStream_t stream = states_[0]->stream();
    auto& diag          = dflash2_phase_diag_;
    const bool diag_on  = diag.enabled;
    if (diag_on) {
        if (diag.pending) {
            // The prior round's materialize (and anything before it) is still in flight; drain it
            // once and read the completed phase events before starting the next round's records.
            CUDA_CHECK(cudaStreamSynchronize(stream));
            dflash2_phase_read_pending(diag, /*print_every=*/16);
        }
        dflash2_event_record(diag.round_begin, stream);
        diag.in_decode = true;
    }
    const std::uint32_t frontier = states_[0]->next_position();
    const std::uint32_t drafts =
        flash::verify_extent(dflash2_window_, dflash2_window_, budget, frontier,
                             plan_->kv_capacity);
    std::uint32_t accepted = 0;
    std::uint32_t verified_drafts = drafts;
    TokenId token          = 0;
    if (drafts == 0) {
        last_stage_capture() = &logits_capture_;
        token                = trunk_->decode(state.context.next_input);
        committed.push_back(token);
        dflash2_capture_committed(frontier, 1);
    } else {
        const std::int32_t k          = static_cast<std::int32_t>(drafts);
        const std::int32_t columns    = k + 1;
        const std::int32_t anchor     = static_cast<std::int32_t>(state.context.next_input);
        const std::int32_t base       = static_cast<std::int32_t>(frontier);
        const std::int32_t lane       = 0;
        // The target forward that filled the ring also ran on this non-blocking stream; drain it
        // before the synchronous small control copies.
        CUDA_CHECK(cudaStreamSynchronize(stream));
        dflash2_sampling_.copy_from_host(&state.sampling, sizeof(state.sampling));
        dflash2_anchors_.copy_from_host(&anchor, sizeof(anchor));
        dflash2_frontiers_.copy_from_host(&base, sizeof(base));
        dflash2_valid_.copy_from_host(&columns, sizeof(columns));
        dflash2_lanes_.copy_from_host(&lane, sizeof(lane));

        flash::DFlash2ProposalCall call{};
        call.anchors       = Tensor(dflash2_anchors_.p, DType::I32, {1});
        call.frontiers     = Tensor(dflash2_frontiers_.p, DType::I32, {1});
        call.valid_columns = Tensor(dflash2_valid_.p, DType::I32, {1});
        call.lanes         = Tensor(dflash2_lanes_.p, DType::I32, {1});
        call.configs       = static_cast<const ops::SamplingConfig*>(dflash2_sampling_.p);
        call.batch         = 1;
        call.width         = columns;
        call.ids           = Tensor(dflash2_ids_.p, DType::I32, {columns, 1});
        call.positions     = Tensor(dflash2_block_positions_.p, DType::I32, {columns, 1});
        call.drafts        = Tensor(dflash2_drafts_.p, DType::I32, {k, 1});
        call.candidates    = Tensor(dflash2_candidates_.p, DType::I32, {16, k, 1});
        call.proposal_q    = Tensor(dflash2_proposal_q_.p, DType::FP32, {16, k, 1});
        call.confidence    = Tensor(dflash2_confidence_.p, DType::FP32, {k, 1});
        if (diag_on) { dflash2_event_record(diag.propose_begin, stream); }
        {
            auto work_scope = dflash2_work_->scope();
            dflash2_drafter_->propose(call, *dflash2_work_, stream);
        }
        if (diag_on) { dflash2_event_record(diag.propose_end, stream); }
        const auto propose_host_begin = diag_on ? std::chrono::steady_clock::now()
                                                : std::chrono::steady_clock::time_point{};
        std::vector<TokenId> proposals(static_cast<std::size_t>(k));
        std::vector<float> confidence(static_cast<std::size_t>(k));
        CUDA_CHECK(cudaMemcpyAsync(proposals.data(), dflash2_drafts_.p,
                                   static_cast<std::size_t>(k) * sizeof(TokenId),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(confidence.data(), dflash2_confidence_.p,
                                   static_cast<std::size_t>(k) * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (diag_on) {
            const double propose_gpu =
                dflash2_event_ms(diag.propose_begin, diag.propose_end);
            const double host_wall = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - propose_host_begin).count();
            diag.propose_ms += propose_gpu;
            // The host block's sync waits for the propose GPU work that the propose event already
            // charges; subtract it so the phases stay non-overlapping.
            diag.propose_host_ms += std::max(0.0, host_wall - propose_gpu);
        }

        // The selector marks how far the conditional chain is worth extending. As with the MTP
        // chain, a positive min_p keeps the first step and stops before the first weak one.
        const float min_p = flash::draft_min_p();
        std::size_t keep  = static_cast<std::size_t>(k);
        if (min_p > 0.0F) {
            keep = 1;
            while (keep < static_cast<std::size_t>(k) && confidence[keep - 1] >= min_p) { ++keep; }
        }
        proposals.resize(keep);
        verified_drafts = static_cast<std::uint32_t>(keep);

        std::vector<TokenId> verify_tokens;
        verify_tokens.reserve(static_cast<std::size_t>(columns));
        verify_tokens.push_back(state.context.next_input);
        verify_tokens.insert(verify_tokens.end(), proposals.begin(), proposals.end());

        if (diag_on) { dflash2_event_record(diag.verify_begin, stream); }
        const TextTrunk::VerificationBaseline baseline =
            trunk_->capture_verification_baseline();
        struct ActionGuard {
            TextTrunk* trunk;
            ~ActionGuard() { trunk->set_gdn_state_action(GdnStateAction::UpdateInPlace); }
        } guard{trunk_.get()};
        trunk_->set_gdn_state_action(GdnStateAction::RecordForReplay);
        last_stage_capture() = &logits_capture_;
        const std::vector<TokenId> predictions = trunk_->decode_span(verify_tokens);
        if (diag_on) { dflash2_event_record(diag.verify_end, stream); }
        if (diag_on) { dflash2_event_record(diag.commit_begin, stream); }
        accepted = flash::accepted_prefix(proposals, predictions);
        committed = flash::commit_tokens(proposals, predictions);
        if (committed.empty()) { committed.push_back(predictions.front()); }
        trunk_->commit_verified_span(verify_tokens, accepted + 1, baseline);
        if (diag_on) { dflash2_event_record(diag.commit_end, stream); }
        dflash2_capture_committed(frontier, static_cast<std::int32_t>(accepted + 1));
    }
    dflash2_stats_.rounds += 1;
    dflash2_stats_.drafted_tokens += verified_drafts;
    dflash2_stats_.accepted_tokens += accepted;
    if (dflash2_stats_.accepted_per_position.size() < dflash2_window_) {
        dflash2_stats_.accepted_per_position.resize(dflash2_window_, 0);
    }
    for (std::uint32_t at = 0; at < accepted && at < dflash2_window_; ++at) {
        dflash2_stats_.accepted_per_position[at] += 1;
    }
    if (diag_on) {
        diag.pending        = true;
        diag.pending_drafts = drafts > 0;
        diag.pending_tokens = committed.size();
        diag.in_decode      = false;
    }
    token = committed.back();
    return token;
}

runtime::BatchedGeneratedRound ProgramImplCore::decode_batch(
    std::span<const std::uint32_t> lanes, std::span<const runtime::RoundBudget> budgets,
    std::span<const runtime::GrammarMask> grammar_masks) {
    if (lanes.size() != budgets.size()) {
        throw std::logic_error("qwen4_exp decode batch membership and budgets differ");
    }
    if (!grammar_masks.empty() && grammar_masks.size() != lanes.size()) {
        throw std::logic_error("qwen4_exp grammar mask rows differ from decode batch membership");
    }

    for (const std::uint32_t lane : lanes) {
        if (lane >= plan_->max_concurrency) {
            throw std::invalid_argument("qwen4_exp decode batch lane is outside the finalized concurrency");
        }
        const LaneState& state = lanes_[lane];
        if (!state.active || !state.context.decode_ready) {
            throw std::logic_error("qwen4_exp decode batch lane is not decode-ready");
        }
    }

    round_tokens_.clear();
    round_row_counts_.clear();
    for (std::size_t index = 0; index < lanes.size(); ++index) {
        const std::uint32_t lane = lanes[index];
        LaneState& state         = lanes_[lane];
        const runtime::RoundBudget& budget = budgets[index];
        const runtime::GrammarMask empty_mask{};
        const runtime::GrammarMask& grammar_mask =
            grammar_masks.empty() ? empty_mask : grammar_masks[index];
        const bool grammar_constrained = grammar_mask.active();
        // The ordinary route (no grammar, no speculative backend) samples with the request's
        // device SamplingConfig; speculative verify spans and grammar rounds keep argmax. Pure
        // greedy (temperature <= 0 with no penalties) also stays on the FP16 argmax path so it is
        // bit-identical to verify and to the pre-sampling behavior; ops::sample (BF16) is only used
        // for genuine sampling/penalties, avoiding an FP16->BF16 cast that can flip near ties.
        const bool ordinary_route = !grammar_constrained && dflash2_drafter_ == nullptr &&
                                    mtp_draft_ == nullptr;
        const ops::SamplingConfig* ordinary_sampling =
            (ordinary_route && sampling_needs_sample(state.sampling))
                ? publish_sampling(state.sampling)
                : nullptr;
        const auto decode_start  = std::chrono::steady_clock::now();
        const std::size_t tokens_before = round_tokens_.size();
        TokenId token = 0;
        if (grammar_constrained) {
            token = trunk_->decode(state.context.next_input, nullptr, grammar_mask);
            state.last_round_token     = token;
            state.has_last_round_token = true;
            round_tokens_.push_back(token);
        } else if (dflash2_drafter_ != nullptr) {
            std::vector<TokenId> committed;
            token = decode_dflash2(state, budget, committed);
            for (const TokenId emitted : committed) {
                state.last_round_token     = emitted;
                state.has_last_round_token = true;
                round_tokens_.push_back(emitted);
            }
        } else if (mtp_draft_ != nullptr) {
            namespace flash = ninfer::targets::qwen3_8_flash_next::detail;
            const std::uint32_t frontier = states_[0]->next_position();
            const std::uint32_t drafts =
                flash::verify_extent(mtp_draft_window_, mtp_draft_window_, budget, frontier,
                                     plan_->kv_capacity);
            const int32_t position = static_cast<std::int32_t>(frontier);
            flash::MtpDraft::RankTensors conditioning{};
            for (int rank = 0; rank < execution_.tp; ++rank) {
                const auto slot = static_cast<std::size_t>(rank);
                conditioning[slot] =
                    Tensor(residual_sinks_[slot]->p, kTextActivationDtype,
                           {TextConfig::residual_width, 1});
            }
            const std::vector<TokenId> proposals =
                flash::draft_chain(*mtp_draft_, conditioning, state.context.next_input, drafts,
                                   position);
            last_stage_capture() = &logits_capture_;
            std::uint32_t accepted = 0;
            std::vector<TokenId> committed;
            if (drafts == 0) {
                // A one-token verify span cannot produce replay records; commit it in place.
                token = trunk_->decode(state.context.next_input);
                committed.push_back(token);
            } else {
                std::vector<TokenId> verify_tokens;
                verify_tokens.reserve(proposals.size() + 1);
                verify_tokens.push_back(state.context.next_input);
                verify_tokens.insert(verify_tokens.end(), proposals.begin(), proposals.end());

                const TextTrunk::VerificationBaseline baseline =
                    trunk_->capture_verification_baseline();
                struct ActionGuard {
                    TextTrunk* trunk;
                    ~ActionGuard() { trunk->set_gdn_state_action(GdnStateAction::UpdateInPlace); }
                } guard{trunk_.get()};
                trunk_->set_gdn_state_action(GdnStateAction::RecordForReplay);
                const std::vector<TokenId> predictions = trunk_->decode_span(verify_tokens);
                accepted = flash::accepted_prefix(proposals, predictions);
                committed = flash::commit_tokens(proposals, predictions);
                if (committed.empty()) { committed.push_back(predictions.front()); }
                trunk_->commit_verified_span(verify_tokens, accepted + 1, baseline);
                // The sink copy is staged on each rank's non-blocking stream; make it visible to
                // the next round's draft before returning.
                {
                    const ScopedDevice scope(states_[0]->device_id());
                    CUDA_CHECK(cudaStreamSynchronize(states_[0]->stream()));
                }
                flash::observe_residual_sink(conditioning[0]);
            }
            mtp_stats_.rounds += 1;
            mtp_stats_.drafted_tokens += static_cast<std::uint64_t>(proposals.size());
            mtp_stats_.accepted_tokens += accepted;
            if (mtp_stats_.accepted_per_position.size() < mtp_draft_window_) {
                mtp_stats_.accepted_per_position.resize(mtp_draft_window_, 0);
            }
            for (std::uint32_t at = 0; at < accepted && at < mtp_draft_window_; ++at) {
                mtp_stats_.accepted_per_position[at] += 1;
            }
            for (const TokenId emitted : committed) {
                state.last_round_token     = emitted;
                state.has_last_round_token = true;
                round_tokens_.push_back(emitted);
            }
            token = state.last_round_token;
        } else if (graph_ != nullptr && !graph_->ready()) {
            ++graph_warm_steps_;
            last_stage_capture() = &logits_capture_;
            token = trunk_->decode(state.context.next_input, ordinary_sampling);
            state.last_round_token     = token;
            state.has_last_round_token = true;
            round_tokens_.push_back(token);
        } else if (graph_ != nullptr && graph_->ready()) {
            token = graph_->replay(state.context.next_input, states_[0]->next_position());
            if (logits_capture_.enabled) {
                const std::uint16_t* words = graph_->logits();
                logits_capture_.words.assign(
                    words, words + static_cast<std::size_t>(TextConfig::vocab));
            }
            state.last_round_token     = token;
            state.has_last_round_token = true;
            round_tokens_.push_back(token);
        } else {
            last_stage_capture() = &logits_capture_;
            token = trunk_->decode(state.context.next_input, ordinary_sampling);
            state.last_round_token     = token;
            state.has_last_round_token = true;
            round_tokens_.push_back(token);
        }
        round_row_counts_.push_back(static_cast<std::int32_t>(round_tokens_.size() - tokens_before));
        state.timings.decode_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - decode_start).count();
    }

    std::uint32_t stride = 0;
    for (const std::int32_t count : round_row_counts_) {
        stride = std::max<std::uint32_t>(stride, static_cast<std::uint32_t>(count));
    }
    if (stride == 0) { stride = 1; }
    padded_tokens_.clear();
    padded_tokens_.reserve(static_cast<std::size_t>(stride) * lanes.size());
    std::size_t cursor = 0;
    for (const std::int32_t count : round_row_counts_) {
        const std::size_t take = static_cast<std::size_t>(count);
        for (std::size_t at = 0; at < take; ++at) { padded_tokens_.push_back(round_tokens_[cursor++]); }
        TokenId fill = take > 0 ? round_tokens_[cursor - 1] : TokenId{0};
        for (std::size_t at = take; at < stride; ++at) { padded_tokens_.push_back(fill); }
    }
    runtime::BatchedGeneratedRound round;
    round.tokens       = padded_tokens_;
    round.row_counts   = round_row_counts_;
    round.row_stride   = stride;
    return round;
}

runtime::ForcedControlResult
ProgramImplCore::forced_control_batch(std::span<const std::uint32_t> lanes,
                                      std::span<const TokenId> row_major_tokens,
                                      std::uint32_t row_stride) {
    if (lanes.empty() || row_stride == 0 ||
        row_major_tokens.size() != static_cast<std::size_t>(row_stride) * lanes.size()) {
        throw std::invalid_argument("qwen4_exp forced control membership is invalid");
    }
    if (dflash2_drafter_ != nullptr || mtp_draft_ != nullptr) {
        throw std::logic_error(
            "qwen4_exp forced thinking control requires the non-speculative text route");
    }

    runtime::ForcedControlResult result;
    result.next_tokens.resize(lanes.size());
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= plan_->max_concurrency) {
            throw std::invalid_argument(
                "qwen4_exp forced control lane is outside the finalized concurrency");
        }
        LaneState& state = lanes_[lane];
        if (!state.active || !state.context.decode_ready) {
            throw std::logic_error("qwen4_exp forced control lane is not decode-ready");
        }
        const std::span<const TokenId> control =
            row_major_tokens.subspan(row * row_stride, row_stride);
        for (const TokenId token : control) {
            if (token < 0 || token >= static_cast<TokenId>(TextConfig::vocab)) {
                throw std::invalid_argument(
                    "qwen4_exp forced control token is outside the vocabulary");
            }
        }

        std::vector<TokenId> feed;
        feed.reserve(static_cast<std::size_t>(row_stride) + 1U);
        feed.push_back(state.context.next_input);
        feed.insert(feed.end(), control.begin(), control.end());

        const auto started = std::chrono::steady_clock::now();
        const ops::SamplingConfig* sampling =
            sampling_needs_sample(state.sampling) ? publish_sampling(state.sampling) : nullptr;
        last_stage_capture() = &logits_capture_;
        // The last control token is the decoded position that samples the continuation, exactly as
        // an ordinary decode round; the prefix before it only advances the model state.
        if (feed.size() > 1) {
            trunk_->prefill(std::span<const TokenId>{feed.data(), feed.size() - 1}, nullptr);
        }
        const TokenId next = trunk_->decode(feed.back(), sampling);
        state.last_round_token     = next;
        state.has_last_round_token = true;
        state.context.next_input   = next;
        state.timings.decode_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        result.next_tokens[row] = next;
    }
    return result;
}

runtime::MixedBatchResult
ProgramImplCore::decode_mixed_batch(std::span<const std::uint32_t> lanes,
                                    std::span<const runtime::RoundBudget> budgets,
                                    std::uint32_t owner_lane,
                                    std::span<const runtime::GrammarMask> grammar_masks) {
    // The per-lane grammar masks are part of the contract. On a mixed unit a grammar-constrained
    // lane's token must come from masked argmax before sampling, exactly as `decode_batch` routes
    // grammar lanes through `TextTrunk::decode(token, nullptr, grammar_mask)`; inactive masks are
    // unconstrained. This target never plans a mixed frame (`supports_mixed_unit()` is false and
    // `mixed_owner_eligible()` is false, serving one active lane), so this path is not reachable
    // through `ConcurrentExecutor`; we still validate and reject rather than silently drop masks.
    if (!grammar_masks.empty() && grammar_masks.size() != lanes.size()) {
        throw std::invalid_argument("qwen4_exp mixed grammar mask rows differ from decode membership");
    }
    (void)budgets;
    (void)owner_lane;
    throw std::logic_error(
        "qwen4_exp text state serves one request and does not plan a mixed decode unit");
}

bool ProgramImplCore::supports_mixed_unit() const noexcept { return false; }

bool ProgramImplCore::mixed_owner_eligible(std::uint32_t lane) const noexcept {
    (void)lane;
    return false;
}

void ProgramImplCore::resolve_prefill_lane(std::uint32_t lane, bool terminal) {
    if (lane >= plan_->max_concurrency) {
        throw std::invalid_argument("qwen4_exp prefill resolution lane is outside the finalized concurrency");
    }
    if (terminal) {
        publish_prefix(lane);
        clear_lane(lane);
    }
}

void ProgramImplCore::resolve_pending_batch(std::span<const std::uint32_t> lanes,
                                            std::span<const std::uint32_t> accepted_tokens,
                                            std::span<const std::uint8_t> terminal,
                                            std::span<const std::uint8_t> cancelled) {
    if (lanes.size() != accepted_tokens.size() || lanes.size() != terminal.size() ||
        lanes.size() != cancelled.size()) {
        throw std::logic_error("qwen4_exp pending batch resolution vectors differ");
    }

    for (std::size_t index = 0; index < lanes.size(); ++index) {
        const std::uint32_t lane = lanes[index];
        if (lane >= plan_->max_concurrency) {
            throw std::invalid_argument("qwen4_exp pending batch lane is outside the finalized concurrency");
        }
        const bool finished = terminal[index] != 0 || cancelled[index] != 0;
        if (!finished && accepted_tokens[index] != 0) {
            LaneState& state = lanes_[lane];
            if (!state.has_last_round_token) {
                throw std::logic_error(
                    "qwen4_exp pending batch has no generated token to continue from");
            }
            state.context.next_input = state.last_round_token;
        }
        if (finished) {
            publish_prefix(lane);
            clear_lane(lane);
        }
    }
}

void ProgramImplCore::discard_pending_batch(std::span<const std::uint32_t> lanes) noexcept {
    for (const std::uint32_t lane : lanes) { abort_lane(lane); }
}

void ProgramImplCore::abort_lane(std::uint32_t lane) noexcept {
    if (lane < plan_->max_concurrency) {
        release_retained(lane);
        clear_lane(lane);
    }
}

bool ProgramImplCore::has_retained_lane(std::uint32_t lane) const noexcept {
    return lane < plan_->max_concurrency && retained_[lane].valid;
}

void ProgramImplCore::evict_retained_lane(std::uint32_t lane) noexcept {
    if (lane < plan_->max_concurrency) { release_retained(lane); }
}

GenerationTimings
ProgramImplCore::generation_timings_lane(std::uint32_t lane) const noexcept {
    return lane < plan_->max_concurrency ? lanes_[lane].timings : GenerationTimings{};
}

SpeculativeStats
ProgramImplCore::speculative_stats_lane(std::uint32_t lane) const noexcept {
    (void)lane;
    return dflash2_drafter_ != nullptr ? dflash2_stats_ : mtp_stats_;
}

MemorySummary ProgramImplCore::memory_summary() const noexcept {
    MemorySummary out;
    out.device                = execution_.dev[0]->device;
    out.max_context           = plan_->capacity;
    out.effective_max_context = Variant::maximum_context;
    out.rope_mode             = RopeMode::Native;
    out.yarn_mscale           = 1.0;
    out.kv_cache              = plan_->kv_cache == KvCacheStorage::Int8Group64
                                    ? KvCacheStorage::Int8Group64
                                    : KvCacheStorage::MixedBf16Fp16;
    out.kv_capacity           = plan_->kv_capacity;
    out.kv_capacity_page_groups = plan_->main_page_groups + 1;
    out.kv_capacity_max_page_groups = plan_->main_page_groups + 1;
    const auto slot = std::size_t{0};
    // The host tier owns every logical token page outside the post-clamp device slot budget. On the
    // device-only path `resident_page_groups == main_page_groups` and both extents are the logical
    // page count (the trailing QSA page included), so these reduce to the historical figures.
    const std::uint32_t logical_pages = plan_->main_page_groups + 1;
    const std::uint32_t device_pages  =
        plan_->resident_page_groups < plan_->main_page_groups ? plan_->resident_page_groups
                                                              : logical_pages;
    out.kv_device_page_groups = device_pages;
    out.kv_host_page_groups   = logical_pages - device_pages;
    out.kv_host_bytes         = states_[slot]->qsa_host_bytes();
    out.kv_spill_count        = states_[slot]->qsa_lifetime_spill_count();
    out.kv_restore_count      = states_[slot]->qsa_lifetime_restore_count();
    const TextResidentStats* resident = models_[slot]->resident;
    if (resident != nullptr) {
        out.weights = ArenaMemorySummary{static_cast<std::size_t>(resident->weights_capacity_bytes),
                                         static_cast<std::size_t>(resident->weights_used_bytes),
                                         static_cast<std::size_t>(resident->weights_used_bytes)};
        out.expert_cache_bytes     = static_cast<std::size_t>(resident->expert_cache_bytes);
        out.expert_scratch_bytes   = static_cast<std::size_t>(resident->expert_scratch_bytes);
        out.expert_cache_pairs     = static_cast<std::size_t>(resident->expert_cache_pairs);
        out.expert_cache_hits      = resident->expert_cache_hits;
        out.expert_cache_misses    = resident->expert_cache_misses;
        out.expert_cache_miss_bytes = resident->expert_cache_miss_bytes;
        out.expert_cpu_experts     = resident->expert_cpu_experts;
        out.expert_cpu_pairs       = resident->expert_cpu_pairs;
        out.expert_cpu_microseconds = resident->expert_cpu_microseconds;
        out.expert_host_bytes      = static_cast<std::size_t>(resident->expert_host_bytes);
    }
    const std::uint64_t state_bytes = states_[slot]->reserved_bytes();
    out.sequence = ArenaMemorySummary{static_cast<std::size_t>(state_bytes),
                                      static_cast<std::size_t>(state_bytes),
                                      static_cast<std::size_t>(state_bytes)};
    out.workspace = ArenaMemorySummary{
        work_arenas_[slot]->capacity() + activation_arenas_[slot]->capacity(),
        work_arenas_[slot]->used() + activation_arenas_[slot]->used(),
        work_arenas_[slot]->peak_used() + activation_arenas_[slot]->peak_used()};
    out.request_transient = ArenaMemorySummary{plan_->request_transient_capacity_bytes, 0, 0};
    out.minimum_runtime_reservation_bytes = plan_->device_reservation_bytes;
    out.runtime_reservation_bytes         = plan_->device_reservation_bytes;
    out.kv_payload_bytes                  = states_[slot]->kv_payload_bytes();
    out.gdn_state_bytes                   = states_[slot]->gdn_state_bytes();
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
        out.host_resident_bytes = static_cast<std::size_t>(usage.ru_maxrss) * 1024U;
    }
    return out;
}

MetricsSnapshot ProgramImplCore::metrics() const noexcept {
    MetricsSnapshot out;
    out.devices.reserve(static_cast<std::size_t>(execution_.tp));
    for (int rank = 0; rank < execution_.tp; ++rank) {
        const auto slot = static_cast<std::size_t>(rank);
        DeviceMemoryMetrics memory;
        memory.device = execution_.dev[slot]->device;
        {
            const ScopedDevice scope(memory.device);
            std::size_t free_bytes  = 0;
            std::size_t total_bytes = 0;
            if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
                memory.free_bytes  = free_bytes;
                memory.total_bytes = total_bytes;
                memory.used_bytes  = total_bytes - free_bytes;
            }
        }
        out.devices.push_back(memory);
    }

    bool active = false;
    for (const LaneState& lane : lanes_) { active = active || lane.active; }
    const std::uint32_t tp = static_cast<std::uint32_t>(execution_.tp);
    const bool int8_kv = plan_->kv_cache == KvCacheStorage::Int8Group64;
    const std::size_t page_token_bytes =
        int8_kv ? Variant::main_page_token_bytes_int8_for_tp(tp)
                : Variant::main_page_token_bytes_for_tp(tp);
    const std::size_t page_index_bytes =
        int8_kv ? Variant::main_page_resident_bytes_int8_for_tp(tp)
                : Variant::main_page_resident_bytes_for_tp(tp);
    const std::size_t page_group_bytes =
        int8_kv ? Variant::bytes_per_main_page_group_int8_for_tp(tp)
                : Variant::bytes_per_main_page_group_for_tp(tp);
    const std::uint32_t logical_pages = plan_->main_page_groups + 1;
    if (plan_->resident_page_groups < plan_->main_page_groups) {
        // Host-tier active: report the device token slots plus the always-resident logical index
        // pages, with a blended per-page cost so the page count and page bytes do not contradict
        // the actual device allocations.
        const std::uint32_t token_pages = plan_->resident_page_groups;
        const std::uint32_t index_pages = logical_pages;
        const std::uint32_t pages       = token_pages + index_pages;
        const std::uint64_t bytes =
            static_cast<std::uint64_t>(token_pages) * page_token_bytes +
            static_cast<std::uint64_t>(index_pages) * page_index_bytes;
        out.main_kv.capacity_pages = pages;
        out.main_kv.mapped_pages   = active ? pages : 0;
        out.main_kv.free_pages     = pages - out.main_kv.mapped_pages;
        out.main_kv.page_bytes     = bytes / pages;
        return out;
    }
    out.main_kv.capacity_pages = logical_pages;
    out.main_kv.mapped_pages   = active ? logical_pages : 0;
    out.main_kv.free_pages     = logical_pages - out.main_kv.mapped_pages;
    out.main_kv.page_bytes     = page_group_bytes;
    return out;
}

PrefixProbe ProgramImplCore::prefix_probe(std::span<const std::uint64_t> hashes) const {
    if (prefix_index_ == nullptr) {
        PrefixProbe probe;
        probe.block_tokens = static_cast<std::uint32_t>(pc::kBlockTokens);
        return probe;
    }
    return probe_prefix(*prefix_index_, shared_tier_.get(),
                        static_cast<std::uint32_t>(execution_.tp), hashes);
}

CapacitySnapshot ProgramImplCore::capacity_snapshot() const noexcept {
    CapacitySnapshot out;
    bool active = false;
    for (const LaneState& lane : lanes_) { active = active || lane.active; }
    out.total_pages     = plan_->main_page_groups + 1;
    out.free_pages      = active ? 0 : out.total_pages;
    out.max_concurrency = plan_->max_concurrency;
    out.max_context     = plan_->capacity;
    out.prefill_chunk   = plan_->prefill_chunk;
    out.recent_prefill_tps =
        last_prefill_seconds_ > 0.0
            ? static_cast<double>(last_prefill_tokens_) / last_prefill_seconds_
            : 0.0;
    return out;
}

void ProgramImplCore::enable_logits_capture(bool enabled) {
    logits_capture_.enabled = enabled;
    if (!enabled) { logits_capture_.words.clear(); }
}

void ProgramImplCore::reset_memory_peaks() noexcept {}

} // namespace ninfer::targets::qwen4_exp::detail::NINFER_QWEN4EXP_RUNTIME_NS
