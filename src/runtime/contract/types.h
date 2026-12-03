#pragma once

#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::runtime {

using ::ninfer::FinishReason;
using ::ninfer::KvCapacityMode;
using ::ninfer::KvCapacityPolicy;
using ::ninfer::OutputChannel;
using ::ninfer::PrefixReuseHint;
using ::ninfer::ResolvedSamplingParameters;
using ::ninfer::StopPolicy;
using ::ninfer::StopString;
using ::ninfer::ThinkingControlOptions;
using ::ninfer::TokenId;

// Engine has already selected the registered model/mode preset, applied every explicit override,
// and validated these values before constructing the runtime request.
struct ResolvedExecutionOptions {
    ResolvedSamplingParameters sampling;
    std::uint32_t requested_output_tokens = 0;
    bool allow_prefix_reuse               = true;
    PrefixReuseHint prefix_reuse_hint;
    ThinkingControlOptions thinking;
};

struct ResolvedRequestOptions {
    ResolvedExecutionOptions execution;
    StopPolicy stop;
    OutputOptions output;
    // Strict tool contract selection + output constraint, passed to `make_output_session`.
    ninfer::ToolChoice tool_choice;
    ninfer::OutputConstraint constraint;
};

enum class ContinuationAction : std::uint8_t {
    Decode,
    ApplyTargetControl,
};

struct OutputDecision {
    std::uint32_t accepted_tokens   = 0;
    FinishReason finish_reason      = FinishReason::None;
    ContinuationAction continuation = ContinuationAction::Decode;

    [[nodiscard]] bool finished() const noexcept { return finish_reason != FinishReason::None; }
};

// One row's grammar token mask for a single sampling position. `mask_words` is `(vocab + 31) / 32`;
// `words` holds `mask_words` uint32 entries, little-endian bit `token_id`. Inactive rows are
// unconstrained. `GrammarSession::masks` may write temporary lookahead rows separately; this
// committed-row mask carries no speculative-draft mutation.
struct GrammarMask {
    std::size_t mask_words = 0;
    std::vector<std::uint32_t> words;

    [[nodiscard]] bool active() const noexcept { return mask_words != 0; }
    [[nodiscard]] bool allows(std::uint32_t token) const noexcept {
        const std::size_t index = token / 32U;
        return index < words.size() && (words[index] & (1U << (token % 32U))) != 0U;
    }
};

// Complete request-lifetime ownership in the three independently exhausted admission domains.
// Values are already rounded to the physical allocation granularity by the target.
struct AdmissionResources {
    std::uint32_t active_lanes     = 0;
    std::uint32_t main_kv_pages    = 0;
    std::uint32_t backend_kv_pages = 0;
};

struct RequestPlanSummary {
    std::uint32_t prompt_tokens           = 0;
    std::uint32_t reusable_prompt_tokens  = 0;
    std::uint32_t requested_output_tokens = 0;
    std::uint32_t effective_output_tokens = 0;
    FinishReason effective_limit_reason   = FinishReason::None;
    std::size_t transient_bytes           = 0;
    std::size_t transient_alignment       = 1;
    AdmissionResources admission;
    std::uint64_t service_work_quanta = 0;
};

struct BeginSummary {
    std::uint32_t prompt_tokens        = 0;
    std::uint32_t reused_prompt_tokens = 0;
    PrefixReusePath prefix_reuse_path  = PrefixReusePath::FullReset;
    PrefixReuseReason prefix_reuse_reason = PrefixReuseReason::None;
    PrefixDivergence prefix_divergence;
};

struct GeneratedRound {
    std::span<const TokenId> tokens;
};

struct BatchedGeneratedRound {
    std::span<const TokenId> tokens;
    std::span<const std::int32_t> row_counts;
    std::uint32_t row_stride = 1;
};

// Result of feeding a forced control span into the model: one next model-origin token per lane,
// aligned with the forced span's lane order.
struct ForcedControlResult {
    std::vector<TokenId> next_tokens;
};

struct PrefillStepResult {
    BeginSummary summary;
    GeneratedRound round;
    std::uint32_t processed_prompt_tokens = 0;
    bool complete                         = false;
};

// One L2 mixed unit's result: the B decode rows' committed tokens plus the folded prefill owner's
// step. The decode half carries the same shape as an ordinary decode round; the owner half carries
// the same shape as one prefill chunk step.
struct MixedBatchResult {
    BatchedGeneratedRound decode;
    PrefillStepResult owner;
};

struct RoundBudget {
    std::uint32_t generated_tokens_remaining = 0;
};

// Target-produced affine reservation curve for one Main KV physical-capacity axis. The byte
// values come from complete target physical layout plans, not from a model geometry formula in
// the common runtime.
struct SequenceCapacityCurve {
    std::uint32_t main_page_tokens                   = 0;
    std::uint32_t minimum_main_page_groups           = 0;
    std::uint32_t maximum_main_page_groups           = 0;
    // Safe lower bound for a device-resident extent below the logical plan. The active request's
    // selection union, write span, and tail must fit in this many device page groups. `0` disables
    // the floor and leaves the logical extent untouched.
    std::uint32_t minimum_resident_main_page_groups  = 0;
    // Split of one logical Main KV page group's device bytes into the host-tier-eligible token
    // K/V planes and the always-device-resident remainder (the index-K plane for flash-next).
    // Their sum must equal `bytes_per_additional_main_page_group` for a host-tier target. qwen3_6
    // leaves the token share at 0 because it never activates the host tier.
    std::size_t main_page_token_bytes                = 0;
    std::size_t main_page_resident_bytes             = 0;
    std::size_t minimum_device_reservation_bytes     = 0;
    std::size_t bytes_per_additional_main_page_group = 0;
    // Additional bytes charged only by `resident_reservation_bytes` (the active host-tier budget).
    // `minimum_device_reservation_bytes` / `bytes_per_additional_main_page_group` keep their
    // historical device-only meaning, so these fields never change a `kv_resident_tokens == 0`
    // plan. `resident_fixed_bytes` covers per-rank buffers that do not scale with pages (QSA tails
    // and span records); the two per-page fields cover per-layer page-table metadata.
    std::size_t resident_fixed_bytes                 = 0;
    std::size_t resident_per_token_page_bytes        = 0;
    std::size_t resident_per_logical_page_bytes      = 0;

    [[nodiscard]] std::size_t reservation_bytes(std::uint32_t main_page_groups) const;
    [[nodiscard]] std::uint32_t resolved_tokens(std::uint32_t main_page_groups) const;
    // Device-resident budget for a split extent: `resident_groups` token page groups plus the
    // `logical_groups` always-resident index page groups (including the trailing QSA page), plus
    // the resident-only fixed and per-page table bytes above. The curve must be zero-intercept and
    // uniform; the token/resident byte split must equal the per-group stride. This is only used by
    // a target that activates the host tier (flash-next).
    [[nodiscard]] std::size_t resident_reservation_bytes(std::uint32_t resident_groups,
                                                         std::uint32_t logical_groups) const;
};

struct KvCapacityResolution {
    KvCapacityMode mode                              = KvCapacityMode::Explicit;
    std::uint32_t main_page_groups                   = 0;
    std::uint32_t maximum_main_page_groups           = 0;
    std::uint32_t resolved_tokens                    = 0;
    // Device-resident extent. Equal to the logical plan when `kv_resident_tokens == 0`; otherwise
    // the admitted capacity stays logical while only this many page groups are budgeted on device.
    std::uint32_t resident_page_groups               = 0;
    std::uint32_t resident_resolved_tokens           = 0;
    std::size_t minimum_runtime_reservation_bytes    = 0;
    std::size_t bytes_per_additional_main_page_group = 0;
    std::size_t runtime_reservation_bytes            = 0;
    std::size_t available_after_weights_bytes        = 0;
    std::size_t available_after_startup_bytes        = 0;
    std::size_t automatic_headroom_bytes             = 0;
    std::size_t planned_slack_bytes                  = 0;
};

} // namespace ninfer::runtime
