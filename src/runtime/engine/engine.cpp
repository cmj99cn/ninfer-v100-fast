#include "ninfer/engine.h"

#include "core/device.h"
#include "product/speculative_options.h"
#include "runtime/contract/sampling.h"
#include "runtime/contract/types.h"
#include "runtime/engine/concurrent_executor.h"
#include "runtime/engine/shared_model.h"
#include "runtime/prefix_cache/shared_host_tier.h"
#include "targets/registry.h"

#include <ninfer/targets/qwen3_6/prepared_prompt.h>
#include <ninfer/targets/qwen4_exp/frontend.h>

#include <concepts>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

namespace ninfer {
namespace {

runtime::ResolvedRequestOptions resolve_request_options(const ModelSamplingDefaults& defaults,
                                                        SamplingMode mode, RequestOptions options) {
    if (options.execution.thinking.budget && *options.execution.thinking.budget == 0) {
        throw std::invalid_argument("thinking budget must be positive");
    }
    runtime::ResolvedRequestOptions resolved;
    resolved.execution.sampling =
        runtime::resolve_sampling(defaults, mode, options.execution.sampling);
    resolved.execution.requested_output_tokens = options.execution.requested_output_tokens;
    resolved.execution.allow_prefix_reuse      = options.execution.allow_prefix_reuse;
    resolved.execution.prefix_reuse_hint       = options.execution.prefix_reuse_hint;
    resolved.execution.thinking                = options.execution.thinking;
    resolved.stop                              = std::move(options.stop);
    resolved.output                            = options.output;
    resolved.tool_choice                       = std::move(options.tool_choice);
    resolved.constraint                        = std::move(options.constraint);
    return resolved;
}

// The TP feature guard here is intentionally small: text, both speculative backends, and the
// Vision tower all have split-aware execution paths, and their concrete `tp > 1` restrictions
// (draft-window bounds, the DFlash width cap, per-variant rejection of `tp > 1`) are enforced by
// the target packages and the family option validation, not in this file. This function only
// resolves the per-rank device list. For context, what that validation relies on:
//
// Every weight either speculative backend needs is already SHARDED by the ShardPlan and
// materialized per device, and the op-level split forms exist and are parity-tested. What decides
// whether a backend is usable is therefore the RUNTIME wiring, not the load plan:
//
//   * MTP is wired. `TextContext::mtp_forward_{stem,tail}_parallel` compose the stem's row-parallel
//     fc (over the two unpacked norm halves -- the pack is skipped entirely), the
//     column-parallel packed attention projection at the shard geometry, the row-parallel output
//     projection and the MTP post-mixer's column/row-parallel pair; the draft head is
//     vocabulary-split with an allgather before the proposal argmax; the verify round records and
//     folds the GDN state per device. `Variant::mtp_*` have array-of-2 split leaves.
//   * DFlash uses its own TP2 proposal/verification path. Proposal features are kept rank-local,
//     the vocabulary head is column-parallel, and only rank 0 consumes the gathered selector
//     image. This avoids treating the drafter as a whole-width single-device graph.
//   * Vision is sharded across the rank group, not replicated. The artifact binds per-rank
//     extents of the FP16 tower: qkv (and its column-parallel bias) splits by head,
//     o_proj/fc2/merger fc2 run row-parallel over the sharded K, and fc1/merger fc1 run
//     column-parallel; patch_embedding, the position embedding, every norm, and the
//     row-parallel output-projection biases stay replicated on every rank, so the residual
//     stream is full-width from the first op. Each rank encodes its own heads, and every
//     row-parallel join (o_proj, fc2, merger fc2) resolves with `allreduce_sum` -- the tower's
//     only collective -- after which rank 0 writes the caller's output while peers keep
//     private copies.
std::vector<int> resolve_execution_device_ids(const EngineOptions& options) {
    if (options.tp != 1 && options.tp != 2 && options.tp != 4) {
        throw std::invalid_argument("EngineOptions.tp must be 1, 2, or 4");
    }
    if (options.devices.empty()) {
        if (options.tp != 1) {
            throw std::invalid_argument("--tp > 1 requires an explicit --devices list");
        }
        return {options.device};
    }
    if (options.devices.size() != static_cast<std::size_t>(options.tp)) {
        throw std::invalid_argument("EngineOptions.devices size must equal tp");
    }
    return options.devices;
}

std::shared_ptr<SharedModel> resolve_shared_model(const EngineOptions& options) {
    if (options.shared_model != nullptr) {
        if (options.shared_model->path() != options.artifact_path) {
            throw std::invalid_argument(
                "EngineOptions.shared_model path does not match EngineOptions.artifact_path");
        }
        return options.shared_model;
    }
    return std::make_shared<SharedModel>(options.artifact_path);
}

std::string context_capacity_error(std::uint32_t prompt_tokens, std::uint32_t max_context) {
    return "prepared prompt has " + std::to_string(prompt_tokens) +
           " tokens, exceeding Engine max_context " + std::to_string(max_context);
}

const targets::qwen3_6::PreparedPromptData& view(const targets::qwen3_6::PreparedPrompt& prompt) {
    return targets::qwen3_6::PreparedPromptAccess::view(prompt);
}

const targets::qwen4_exp::PreparedPromptData& view(const targets::qwen4_exp::PreparedPrompt& prompt) {
    return targets::qwen4_exp::PreparedPromptAccess::view(prompt);
}

template <class Instance>
concept SharedTierCompatible = requires (Instance& instance) {
    instance.program->shared_host_tier();
    instance.program->set_shared_tier_owner(std::uint64_t{0});
};

template <class Instance>
concept ExecutorCompatible = requires (Instance& instance) {
    typename Instance::Package;
    typename Instance::Package::Program;
    typename Instance::Package::RequestBasePlan;
    typename Instance::Package::RequestPlan;

    instance.program->admission_capacity();
    instance.program->metrics();
    instance.program->plan_request_base(std::declval<const typename Instance::Package::PreparedPrompt&>(),
                                        std::declval<const runtime::ResolvedExecutionOptions&>());
    instance.program->plan_request_for_lane(std::uint32_t{0},
                                            std::declval<const typename Instance::Package::PreparedPrompt&>(),
                                            std::declval<const typename Instance::Package::RequestBasePlan&>());
    instance.program->can_admit_lane(std::uint32_t{0},
                                     std::declval<const typename Instance::Package::RequestPlan&>());
    instance.program->can_admit_lane_after_retained_eviction(
        std::uint32_t{0}, std::declval<const typename Instance::Package::RequestPlan&>());
    instance.program->admission_cache_residue();
    instance.program->start_prefill_lane(std::uint32_t{0},
                                         std::declval<typename Instance::Package::PreparedPrompt&&>(),
                                         std::declval<typename Instance::Package::RequestPlan&&>(),
                                         std::declval<runtime::TransientRegion>());
    instance.program->advance_prefill_lane(std::uint32_t{0});
    instance.program->decode_batch(std::span<const std::uint32_t>{},
                                   std::span<const runtime::RoundBudget>{});
    instance.program->resolve_pending_batch(std::span<const std::uint32_t>{},
                                            std::span<const std::uint32_t>{},
                                            std::span<const std::uint8_t>{},
                                            std::span<const std::uint8_t>{});
    instance.program->abort_lane(std::uint32_t{0});
    instance.program->has_retained_lane(std::uint32_t{0});
    instance.program->evict_retained_lane(std::uint32_t{0});
    instance.program->resolve_prefill_lane(std::uint32_t{0}, false);
    instance.program->generation_timings_lane(std::uint32_t{0});
    instance.program->speculative_stats_lane(std::uint32_t{0});
    instance.program->prefix_probe(std::span<const std::uint64_t>{});
    instance.program->memory_summary();
    instance.program->capacity_snapshot();
    instance.program->reset_memory_peaks();
    instance.program->last_round_logits_bf16();
    instance.program->enable_logits_capture(false);
    instance.program->enable_peer_egress_check(false);
    instance.program->peer_egress_check_rounds();
    instance.program->peer_egress_check_mismatches();
    instance.program->shared_host_tier();
    instance.program->set_shared_tier_owner(std::uint64_t{0});
    instance.program->decode_mixed_batch(std::span<const std::uint32_t>{},
                                         std::span<const runtime::RoundBudget>{},
                                         std::uint32_t{0},
                                         std::span<const runtime::GrammarMask>{});
    instance.program->supports_mixed_unit();
    instance.program->mixed_owner_eligible(std::uint32_t{0});
};

} // namespace

class PreparedPrompt::Impl {
public:
    using PreparedValue =
        std::variant<targets::qwen3_6::PreparedPrompt, targets::qwen4_exp::PreparedPrompt>;

    Impl(PromptSummary prompt_summary, PromptPreparationStats preparation, SamplingMode mode,
         PreparedValue prepared)
        : summary(std::move(prompt_summary)), prepare(std::move(preparation)), sampling_mode(mode),
          value(std::move(prepared)) {}

    PromptSummary summary;
    PromptPreparationStats prepare;
    SamplingMode sampling_mode = SamplingMode::Thinking;
    PreparedValue value;
};

PreparedPrompt::PreparedPrompt() noexcept                            = default;
PreparedPrompt::~PreparedPrompt()                                    = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

const PromptSummary& PreparedPrompt::summary() const noexcept {
    static const PromptSummary empty;
    return impl_ != nullptr ? impl_->summary : empty;
}

const PromptPreparationStats& PreparedPrompt::preparation_stats() const noexcept {
    static const PromptPreparationStats empty;
    return impl_ != nullptr ? impl_->prepare : empty;
}

PreparedPrompt::operator bool() const noexcept { return impl_ != nullptr; }

std::vector<TokenId> PreparedPrompt::debug_token_ids() const {
    if (impl_ == nullptr) { throw std::logic_error("PreparedPrompt is empty"); }
    return std::visit([](const auto& prepared) { return view(prepared).token_ids; },
                      impl_->value);
}

std::span<const std::uint64_t> PreparedPrompt::block_hashes() const {
    if (impl_ == nullptr) { throw std::logic_error("PreparedPrompt is empty"); }
    return std::visit([](const auto& prepared) {
        return std::span<const std::uint64_t>(view(prepared).block_hashes);
    },
                      impl_->value);
}

std::uint32_t PreparedPrompt::token_count() const noexcept {
    if (impl_ == nullptr) { return 0; }
    return static_cast<std::uint32_t>(
        std::visit([](const auto& prepared) { return view(prepared).token_ids.size(); },
                   impl_->value));
}

class GenerationHandle::Impl {
public:
    class Concept {
    public:
        virtual ~Concept() = default;
        virtual GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) = 0;
    };

    template <class Submission>
    class Model final : public Concept {
    public:
        Model(std::shared_ptr<void> keep_alive, Submission submission)
            : keep_alive_(std::move(keep_alive)), submission_(std::move(submission)) {}

        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) override {
            return submission_.wait(sink, cancellation);
        }

    private:
        std::shared_ptr<void> keep_alive_;
        Submission submission_;
    };

    template <class Submission>
    Impl(std::shared_ptr<void> keep_alive, Submission submission,
         ResolvedSamplingParameters sampling)
        : state_(std::make_unique<Model<Submission>>(std::move(keep_alive), std::move(submission))),
          sampling_(sampling) {}

    GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
        return state_->wait(sink, cancellation);
    }

    [[nodiscard]] const ResolvedSamplingParameters& resolved_sampling() const noexcept {
        return sampling_;
    }

private:
    std::unique_ptr<Concept> state_;
    ResolvedSamplingParameters sampling_;
};

GenerationHandle::GenerationHandle() noexcept                              = default;
GenerationHandle::~GenerationHandle()                                      = default;
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept            = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;

GenerationHandle::GenerationHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

GenerationHandle::operator bool() const noexcept { return impl_ != nullptr; }

const ResolvedSamplingParameters& GenerationHandle::resolved_sampling() const noexcept {
    static const ResolvedSamplingParameters empty;
    return impl_ != nullptr ? impl_->resolved_sampling() : empty;
}

GenerationResult GenerationHandle::wait(OutputSink* sink, const CancellationView& cancellation) {
    if (impl_ == nullptr) { throw std::logic_error("GenerationHandle is empty"); }
    std::unique_ptr<Impl> impl = std::move(impl_);
    return impl->wait(sink, cancellation);
}

class Engine::Impl {
public:
    using Executor27 = runtime::ConcurrentExecutor<targets::Qwen3_6_27BInstance>;
    using Executor35 = runtime::ConcurrentExecutor<targets::Qwen3_6_35BA3BInstance>;
    using ExecutorFlashNext =
        runtime::ConcurrentExecutor<targets::Qwen3_8_FlashNextInstance>;
    using Executor = std::variant<std::monostate, std::unique_ptr<Executor27>,
                                  std::unique_ptr<Executor35>,
                                  std::unique_ptr<ExecutorFlashNext>>;

    explicit Impl(EngineOptions engine_options)
        : options(std::move(engine_options)),
          shared_model(resolve_shared_model(options)),
          execution(resolve_execution_device_ids(options)) {
        DeviceContext& device = execution.primary();
        auto constructed      = targets::construct_target(options, execution, *shared_model);
        active                = std::move(constructed.active);
        load                  = std::move(constructed.load);
        sampling_defaults     = constructed.sampling_defaults;
        std::visit(
            [&](auto& target_ptr) {
                if (target_ptr == nullptr) { return; }
                using Instance =
                    typename std::remove_reference_t<decltype(target_ptr)>::element_type;
                if constexpr (SharedTierCompatible<Instance>) {
                    shared_host_tier = target_ptr->program->shared_host_tier();
                    if (shared_host_tier != nullptr) {
                        owner_id = shared_host_tier->allocate_owner();
                        target_ptr->program->set_shared_tier_owner(owner_id);
                    }
                }
            },
            active);
        executor              = std::visit(
            [&](auto& target_ptr) -> Executor {
                using Instance =
                    typename std::remove_reference_t<decltype(target_ptr)>::element_type;
                if constexpr (ExecutorCompatible<Instance>) {
                    return std::make_unique<runtime::ConcurrentExecutor<Instance>>(
                        *target_ptr, options, device);
                } else {
                    return std::monostate{};
                }
            },
            active);
    }

    ~Impl() noexcept {
        executor.emplace<std::monostate>();
        // Destroy the Program (which drops its cache pins and releases its tap manifests) before
        // retiring the owner and dropping the shared tier.
        active = targets::ActiveTarget{};
        if (shared_host_tier != nullptr) {
            if (owner_id != 0) { shared_host_tier->retire_owner(owner_id); }
            shared_host_tier.reset();
        }
        for (int rank = execution.tp - 1; rank >= 0; --rank) {
            try {
                execution.dev[static_cast<std::size_t>(rank)]->synchronize();
            } catch (...) {}
        }
    }

    EngineOptions options;
    std::shared_ptr<SharedModel> shared_model;
    std::shared_ptr<SharedHostTier> shared_host_tier;
    std::uint64_t owner_id = 0;
    // One or two devices. `execution.primary()` is rank 0 -- the device the executor thread binds
    // to, the one that owns request bookkeeping, sampling and the emitted tokens.
    ExecutionContext execution;
    targets::ActiveTarget active;
    LoadSummary load;
    ModelSamplingDefaults sampling_defaults;
    Executor executor;
};

Engine::Engine(EngineOptions options) {
    product::validate_speculative_draft_artifact(options.speculative,
                                                 options.speculative_draft_artifact);
    impl_ = std::make_shared<Impl>(std::move(options));
}

Engine::~Engine()                            = default;
Engine::Engine(Engine&&) noexcept            = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

PreparedPrompt Engine::prepare(PromptInput input, const PreparationControl& control) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    const SamplingMode sampling_mode =
        input.options.enable_thinking ? SamplingMode::Thinking : SamplingMode::NonThinking;
    return std::visit(
        [&](const auto& target_ptr) -> PreparedPrompt {
            if (target_ptr == nullptr) { throw std::logic_error("Engine target is not active"); }
            auto prepared      = target_ptr->loaded->frontend.prepare(std::move(input), control);
            PromptSummary info = prepared.summary();
            if (info.prompt_tokens > target_ptr->capacity) {
                throw RequestError(
                    RequestErrorKind::ContextLengthExceeded,
                    context_capacity_error(info.prompt_tokens, target_ptr->capacity));
            }
            const PromptPreparationStats preparation = prepared.preparation_stats();
            return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(
                info, preparation, sampling_mode,
                PreparedPrompt::Impl::PreparedValue(std::move(prepared))));
        },
        impl_->active);
}

PreparedPrompt Engine::prepare_tokens(std::vector<TokenId> token_ids,
                                      bool allow_prefix_identity) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](const auto& target_ptr) -> PreparedPrompt {
            if (target_ptr == nullptr) { throw std::logic_error("Engine target is not active"); }
            auto prepared      = target_ptr->loaded->frontend.prepare_tokens(std::move(token_ids),
                                                                             allow_prefix_identity);
            PromptSummary info = prepared.summary();
            if (info.prompt_tokens > target_ptr->capacity) {
                throw RequestError(
                    RequestErrorKind::ContextLengthExceeded,
                    context_capacity_error(info.prompt_tokens, target_ptr->capacity));
            }
            const PromptPreparationStats preparation = prepared.preparation_stats();
            return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(
                info, preparation, SamplingMode::Thinking,
                PreparedPrompt::Impl::PreparedValue(std::move(prepared))));
        },
        impl_->active);
}

std::uint32_t Engine::count_tokens(PromptInput input, const PreparationControl& control) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](const auto& target_ptr) {
            if (target_ptr == nullptr) { throw std::logic_error("Engine target is not active"); }
            return target_ptr->loaded->frontend.count_tokens(std::move(input), control);
        },
        impl_->active);
}

PromptCapabilities Engine::prompt_capabilities() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& target_ptr) {
            if (target_ptr == nullptr) { throw std::logic_error("Engine target is not active"); }
            return target_ptr->loaded->frontend.prompt_capabilities();
        },
        impl_->active);
}

ModelSamplingDefaults Engine::sampling_defaults() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->sampling_defaults;
}

GenerationHandle Engine::submit(PreparedPrompt prompt, RequestOptions options,
                                std::chrono::steady_clock::time_point pending_deadline) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (prompt.impl_ == nullptr) { throw std::invalid_argument("PreparedPrompt is empty"); }

    runtime::ResolvedRequestOptions resolved_options = resolve_request_options(
        impl_->sampling_defaults, prompt.impl_->sampling_mode, std::move(options));
    const ResolvedSamplingParameters resolved_sampling = resolved_options.execution.sampling;

    const PromptSummary prompt_summary = prompt.impl_->summary;
    if (prompt_summary.prompt_tokens > impl_->options.max_context) {
        throw RequestError(
            RequestErrorKind::ContextLengthExceeded,
            context_capacity_error(prompt_summary.prompt_tokens, impl_->options.max_context));
    }
    const double prepare_seconds = prompt.impl_->prepare.seconds;
    if (resolved_options.execution.requested_output_tokens == 0) {
        struct ImmediateSubmission {
            GenerationResult result;

            GenerationResult wait(OutputSink*, const CancellationView& cancellation) {
                if (cancellation.requested()) { result.finish_reason = FinishReason::Cancelled; }
                return std::move(result);
            }
        } immediate;

        immediate.result.prompt                     = prompt_summary;
        immediate.result.finish_reason              = FinishReason::OutputLimit;
        immediate.result.thinking.configured_budget = resolved_options.execution.thinking.budget;
        immediate.result.timings.prepare_seconds    = prepare_seconds;
        immediate.result.timings.total_seconds      = prepare_seconds;
        prompt.impl_.reset();
        return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
            impl_, std::move(immediate), resolved_sampling));
    }

    return std::visit(
        [&](auto& executor) -> GenerationHandle {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (std::is_same_v<Executor, std::monostate>) {
                throw std::logic_error("concurrent Engine executor is unavailable");
            } else {
                using ExecutorType = typename Executor::element_type;
                auto submission = executor->submit(
                    std::get<typename ExecutorType::Package::PreparedPrompt>(
                        std::move(prompt.impl_->value)),
                    prompt_summary, prepare_seconds, std::move(resolved_options),
                    pending_deadline);
                return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
                    impl_, std::move(submission), resolved_sampling));
            }
        },
        impl_->executor);
}

GenerationResult Engine::generate(PreparedPrompt prompt, RequestOptions options, OutputSink* sink,
                                  const CancellationView& cancellation) {
    return submit(std::move(prompt), std::move(options)).wait(sink, cancellation);
}

const EngineOptions& Engine::options() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->options;
}

std::shared_ptr<SharedModel> Engine::shared_model() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->shared_model;
}

std::shared_ptr<SharedHostTier> Engine::shared_host_tier() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->shared_host_tier;
}

LoadSummary Engine::load_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->load;
}

MemorySummary Engine::memory_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& executor) -> MemorySummary {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (std::is_same_v<Executor, std::monostate>) {
                throw std::logic_error("concurrent Engine executor is unavailable");
            } else {
                return executor->memory_summary();
            }
        },
        impl_->executor);
}

MediaCacheSummary Engine::media_cache_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& target_ptr) {
            if (target_ptr == nullptr) { throw std::logic_error("Engine target is not active"); }
            return target_ptr->loaded->frontend.media_cache_summary();
        },
        impl_->active);
}

RuntimeStats Engine::runtime_stats() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& executor) -> RuntimeStats {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (std::is_same_v<Executor, std::monostate>) {
                throw std::logic_error("concurrent Engine executor is unavailable");
            } else {
                return executor->runtime_stats();
            }
        },
        impl_->executor);
}

MetricsSnapshot Engine::metrics() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& executor) -> MetricsSnapshot {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (std::is_same_v<Executor, std::monostate>) {
                throw std::logic_error("concurrent Engine executor is unavailable");
            } else {
                return executor->metrics();
            }
        },
        impl_->executor);
}

PrefixProbe Engine::prefix_probe(const PreparedPrompt& prompt) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (prompt.impl_ == nullptr) { throw std::invalid_argument("PreparedPrompt is empty"); }
    const std::span<const std::uint64_t> hashes = prompt.block_hashes();
    return std::visit(
        [&](const auto& executor) -> PrefixProbe {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (std::is_same_v<Executor, std::monostate>) {
                throw std::logic_error("concurrent Engine executor is unavailable");
            } else {
                return executor->prefix_probe(hashes);
            }
        },
        impl_->executor);
}

PrefixProbe Engine::prefix_probe(std::span<const std::uint64_t> block_hashes) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](const auto& executor) -> PrefixProbe {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (std::is_same_v<Executor, std::monostate>) {
                throw std::logic_error("concurrent Engine executor is unavailable");
            } else {
                return executor->prefix_probe(block_hashes);
            }
        },
        impl_->executor);
}

std::optional<std::pair<PrefixProbe, CapacitySnapshot>>
Engine::try_probe_and_capacity(std::span<const std::uint64_t> block_hashes) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](const auto& executor) -> std::optional<std::pair<PrefixProbe, CapacitySnapshot>> {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (std::is_same_v<Executor, std::monostate>) {
                throw std::logic_error("concurrent Engine executor is unavailable");
            } else {
                return executor->try_probe_and_capacity(block_hashes);
            }
        },
        impl_->executor);
}

CapacitySnapshot Engine::capacity_snapshot() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& executor) -> CapacitySnapshot {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (std::is_same_v<Executor, std::monostate>) {
                throw std::logic_error("concurrent Engine executor is unavailable");
            } else {
                return executor->capacity_snapshot();
            }
        },
        impl_->executor);
}

std::vector<std::uint16_t> Engine::debug_last_round_logits_bf16() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& executor) -> std::vector<std::uint16_t> {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (std::is_same_v<Executor, std::monostate>) {
                throw std::logic_error("concurrent Engine executor is unavailable");
            } else {
                return executor->debug_last_round_logits_bf16();
            }
        },
        impl_->executor);
}

void Engine::debug_enable_logit_capture(bool enabled) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    std::visit(
        [enabled](const auto& executor) {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (std::is_same_v<Executor, std::monostate>) {
                throw std::logic_error("concurrent Engine executor is unavailable");
            } else {
                executor->debug_enable_logit_capture(enabled);
            }
        },
        impl_->executor);
}

void Engine::debug_enable_peer_egress_check(bool enabled) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    std::visit(
        [enabled](const auto& executor) {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (std::is_same_v<Executor, std::monostate>) {
                throw std::logic_error("concurrent Engine executor is unavailable");
            } else {
                executor->debug_enable_peer_egress_check(enabled);
            }
        },
        impl_->executor);
}

std::pair<std::uint64_t, std::uint64_t> Engine::debug_peer_egress_check_counts() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& executor) -> std::pair<std::uint64_t, std::uint64_t> {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (std::is_same_v<Executor, std::monostate>) {
                throw std::logic_error("concurrent Engine executor is unavailable");
            } else {
                return executor->debug_peer_egress_check_counts();
            }
        },
        impl_->executor);
}

void Engine::reset_memory_peaks() noexcept {
    if (impl_ == nullptr) { return; }
    std::visit(
        [](auto& executor) {
            using Executor = std::remove_cvref_t<decltype(executor)>;
            if constexpr (!std::is_same_v<Executor, std::monostate>) {
                executor->reset_memory_peaks();
            }
        },
        impl_->executor);
}

} // namespace ninfer
