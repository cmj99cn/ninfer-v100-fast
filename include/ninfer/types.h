#pragma once

#include <chrono>
#include <cstddef>
#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace ninfer {

using TokenId = std::int32_t;

inline constexpr std::uint32_t kMaximumConcurrency = 8;
// Aggregate encoded image/video payload retained by one prompt, independent of item count.
inline constexpr std::size_t kMaximumPromptMediaBytes = 256ULL << 20;
inline constexpr std::size_t kDefaultMediaCacheBytes  = 1ULL << 30;
inline constexpr std::size_t kDefaultMediaLiveBytes   = 2ULL << 30;

enum class KvCacheStorage : std::uint8_t {
    BFloat16,
    Float16,
    Int8Group64,
    // IQ4_NL-G32: 4-bit codes indexing a 16-entry asymmetric LUT (kvalues_iq4nl), one FP16 scale
    // per contiguous 32-value group along the head dim. Same fused-codec model as Int8Group64;
    // logical decode is LUT[code] * FP16(scale) (docs/maintainer/iq4nl-kv-plan.md).
    Int4NLGroup32,
    // K and index pages BF16, V pages FP16 — the Qwen3.8-Flash-Next QSA layout. Reported by that
    // package's memory summary; not a selectable Engine KV codec.
    MixedBf16Fp16,
};

enum class KvCapacityMode : std::uint8_t {
    Explicit,
    Automatic,
};

inline constexpr std::size_t kDefaultKvCapacityHeadroomBytes = 1024ULL * 1024ULL * 1024ULL;

struct KvCapacityPolicy {
    KvCapacityMode mode                  = KvCapacityMode::Explicit;
    std::uint32_t explicit_tokens        = 2048;
    std::size_t automatic_headroom_bytes = 0;

    [[nodiscard]] static constexpr KvCapacityPolicy
    explicit_capacity(std::uint32_t tokens) noexcept {
        return KvCapacityPolicy{KvCapacityMode::Explicit, tokens, 0};
    }

    [[nodiscard]] static constexpr KvCapacityPolicy
    automatic(std::size_t headroom_bytes = kDefaultKvCapacityHeadroomBytes) noexcept {
        return KvCapacityPolicy{KvCapacityMode::Automatic, 0, headroom_bytes};
    }
};

enum class ProposalHead : std::uint8_t {
    Full,
    Optimized,
};

// Rotary position-embedding regime. `Native` is the checkpoint's own RoPE: the registered native
// context capacity is the ceiling and nothing about the rope path changes. `Yarn` applies YaRN
// frequency correction (`--yarn-factor` x `--yarn-origin`), which raises the addressable context
// ceiling to `yarn_origin * yarn_factor` and substitutes a corrected inverse-frequency table plus
// an `mscale` multiplier inside the rope kernels. Native is bit-for-bit the pre-YaRN path.
enum class RopeMode : std::uint8_t {
    Native,
    Yarn,
};

// Product ceiling on any YaRN-extended context, independent of factor/origin.
inline constexpr std::uint32_t kMaximumYarnContext = 1048576;

enum class SpeculativeBackend : std::uint8_t {
    None,
    Mtp,
    DFlash,
    // Flash-Next's companion drafter. Its weights live in a separate artifact selected by
    // EngineOptions::speculative_draft_artifact; unlike MTP it is not embedded in the main
    // artifact. Appended so the existing enumerator values stay stable.
    DFlash2,
};

struct SpeculativeOptions {
    SpeculativeBackend backend = SpeculativeBackend::None;
    std::uint32_t draft_tokens = 0;
    ProposalHead proposal_head = ProposalHead::Full;
};

// Expert residency policy for the qwen3.8-flash-next package. `Resident` keeps the demand-filled
// (or profile-seeded) slot set untouched. `Layered` adds routing-driven swaps between slots, but
// with `--expert-cache-profile` it degrades to `Resident`: the profile is only a residency seed and
// prefetch/eviction hint, not a zero-miss correctness contract. A routed expert that misses is
// still admitted on demand (correctness first); freezing disables only active swaps. In this fork
// every miss is an H2D copy plus GPU recompute, so proactively swapping the seed set out can only
// add bus traffic without moving any bytes off the bus.
enum class ExpertMode : std::uint8_t {
    Resident,
    Layered,
};

// Where the qwen3.8-flash-next package keeps the expert code/scale bytes that are not resident in
// the device slot cache. `Device` is the existing behavior: each miss is read from the artifact
// through HostPairSource and copied H2D. `Disk` makes that artifact-backed read the explicit
// residency (the bytes stay in the artifact file). `Host` pre-reads a budgeted set of pairs into a
// pinned host arena at startup and serves pulls from it, falling back to the artifact for pairs
// the arena does not hold. Every mode lands the same stored bytes, so tokens never change.
enum class ExpertResidency : std::uint8_t {
    Device,
    Host,
    Disk,
};

// Background page-cache prewarm of this rank's expert pairs. `Auto` enables it when a static
// `--expert-cache-profile` is present (the hot-to-cold order is then known); `On` enables it with
// natural layer/expert order; `Off` disables it. The byte source is unchanged in every case.
enum class ExpertPrewarm : std::uint8_t {
    Off,
    On,
    Auto,
};

// Content-addressed prefix-cache configuration. The cache stores reusable sequence states along
// the prompt's block path so any request sharing a prefix can resume from the deepest surviving
// boundary, independent of which session created it. This is device-only in the current milestone;
// when `enabled` is false the engine uses only the legacy owner/checkpoint reuse paths.
struct PrefixCacheOptions {
    bool enabled                 = false;
    // Extra per-lane state-image slots reserved for cache snapshots. Zero derives
    // `max_concurrency + 1` at startup.
    std::uint32_t snapshot_slots = 0;
    // Cap on new snapshots captured per request. Zero derives `2` without a host tier.
    std::uint32_t max_new_taps   = 0;
    // Geometric ladder spacing in tokens. Zero derives `max(4096, 2 * prefill_chunk)`.
    std::uint32_t ladder_tokens  = 0;
    // Minimum token gap between ladder taps. Zero derives `max(1024, prefill_chunk)`.
    std::uint32_t min_gap        = 0;
    // Pinned host RAM for the prefix pool in MiB. Zero = device-only (M1).
    std::uint32_t host_cache_mib = 0;
};

struct LoadProgress {
    std::function<void(std::string_view phase, std::uint64_t done, std::uint64_t total)> callback;
};

class SharedModel;
class SharedHostTier;

struct EngineOptions {
    std::filesystem::path artifact_path;
    int device = 0;
    // Tensor-parallel degree: 1 (default, single device), 2, or 4. `tp > 1` splits the resident
    // model across that many CUDA devices and requires `devices` to name exactly `tp` distinct
    // ids of the same compute capability. It is supported by the 27B execution package
    // (`qwen3.6-27b`, `qwen3.8-27b`) with `SpeculativeBackend::None` or `Mtp`; `qwen3.6-35b-a3b`,
    // `SpeculativeBackend::DFlash`, and `enable_vision` are rejected at construction. `tp == 1`
    // is bit-identical to the single-device path.
    int tp = 1;
    // Explicit device ids, one per tp rank. Empty means "derive from `device`" (i.e. {device});
    // this lets callers that construct EngineOptions directly (tests, embedders) omit it. When
    // non-empty its size must equal tp.
    std::vector<int> devices;
    std::uint32_t max_context          = 2048; // Exact logical ceiling of each request.
    // Rotary regime. `RopeMode::Yarn` raises the ceiling `max_context` is validated against from
    // the variant's registered native capacity to `yarn_origin * yarn_factor` (capped at
    // `kMaximumYarnContext`); `yarn_origin` must equal that registered native capacity. Native
    // leaves every rope call site on the checkpoint's own constant frequency table.
    RopeMode rope_mode                 = RopeMode::Native;
    double yarn_factor                 = 4.0;
    std::uint32_t yarn_origin          = 262144;
    KvCapacityPolicy kv_capacity       = KvCapacityPolicy::explicit_capacity(2048);
    // Device-resident KV budget in tokens, decoupled from the logical `kv_capacity` admission
    // ceiling. `0` (default) keeps the device extent equal to the logical capacity. A positive value
    // below the logical capacity is only supported by the qwen3.8-flash-next package, and requires
    // speculative decoding and prefix caching to be disabled until host-tier paging is activated.
    std::uint32_t kv_resident_tokens   = 0;
    // Pinned host slab budget for the KV host tier in MiB. `0` (default) sizes the slab to cover
    // every logical token page. A non-zero value is validated per QSA layer against the full logical
    // slab (`value / qsa_layers` must cover all logical pages) and is rejected at construction when
    // smaller; it is a pinned-host lower bound, not an arbitrarily shrinkable budget. Only
    // meaningful when `kv_resident_tokens != 0`.
    std::uint32_t kv_host_mib          = 0;
    std::uint32_t max_concurrency      = 1;
    std::uint32_t max_pending_requests = 16;
    std::uint32_t pending_timeout_ms   = 30000;
    std::uint32_t prefill_chunk        = 1024;
    KvCacheStorage kv_cache            = KvCacheStorage::BFloat16;
    SpeculativeOptions speculative;
    // Companion artifact holding the DFlash2 drafter weights. Required when
    // `speculative.backend == SpeculativeBackend::DFlash2` and ignored by every other backend.
    std::filesystem::path speculative_draft_artifact;
    PrefixCacheOptions prefix_cache;
    // Expert residency cache for the qwen3.8-flash-next package, in MiB per rank. `0` selects the
    // automatic plan: the measured routing-skew coverage target, or the device memory the Engine
    // has left for the cache, whichever gives the smaller pair count. An explicit value larger than
    // that memory is rejected at construction with the available budget. Every other package
    // resolves this field to zero and is unaffected by it.
    std::uint32_t expert_cache_mib = 0;
    // When set, the qwen3.8-flash-next package seeds its resident expert set from this static
    // profile and freezes the device lookup table. Empty keeps demand-filled residency.
    std::filesystem::path expert_cache_profile;
    // `Layered` enables routing-driven expert swaps only without a static profile; otherwise the
    // profile's frozen zero-miss set is preserved. Default `Resident` is the existing behavior.
    ExpertMode expert_mode = ExpertMode::Resident;
    // Expert byte source. `Device` (default) preserves the existing artifact-backed miss path;
    // `Disk` names that path explicitly; `Host` adds a pinned host arena for the hottest pairs.
    ExpertResidency expert_residency = ExpertResidency::Device;
    // Pinned host arena budget in MiB, used only by `ExpertResidency::Host`. Zero selects the
    // built-in 4096 MiB budget. A pair outside the arena falls back to the artifact read.
    std::uint32_t expert_host_mib = 4096;
    // CPU share of a narrow call's missing Flash-Next experts. 0 (default) copies every miss to
    // the GPU; a value in (0, 1] routes that share to the family's NVFP4 CPU products; -1 selects
    // the fitted (auto) share. `expert_cpu_threads` bounds the host pool, 0 = pool_cpu_count().
    double expert_dma_share = 0.0;
    std::uint32_t expert_cpu_threads = 0;
    // Background page-cache prewarm of the expert artifact, budgeted from MemAvailable minus this
    // reserve. `Auto` follows the presence of `expert_cache_profile` (hot-to-cold order); `On`
    // forces it, `Off` disables it. The reserve also covers the device arena, KV, and other tenants.
    ExpertPrewarm expert_prewarm = ExpertPrewarm::Auto;
    std::uint32_t prewarm_reserve_gib = 12;
    std::size_t media_cache_bytes = kDefaultMediaCacheBytes;
    std::size_t media_live_bytes  = kDefaultMediaLiveBytes;
    // Zero selects a bounded worker count from the detected host concurrency.
    std::uint32_t media_preprocess_threads = 0;
    bool enable_vision                     = false;
    // CUDA Graph capture for decode. The CLI and server default this off when `tp > 1` because the
    // multi-device graph replays with GPU idle bubbles and is slower than eager on the V100
    // target, and on when `tp == 1`; both modes produce the same tokens. Set explicitly to
    // override either default.
    bool use_cuda_graph                    = true;
    LoadProgress load_progress;
    // Process-level artifact reader shared by Engines loading the same path. Null creates one for
    // this Engine. The reader is not safe for concurrent materialization.
    std::shared_ptr<SharedModel> shared_model;
    // Process-level pinned-host cache tier. When set, the target Program uses it instead of
    // creating a private HostSlabPool; its geometry must match this artifact and tp.
    std::shared_ptr<SharedHostTier> shared_host_tier;
    // Create and publish a tier for this Engine when `shared_host_tier` is null. Requires
    // `prefix_cache.host_cache_mib > 0`, which supplies the tier's host budget.
    bool create_shared_host_tier = false;
};

enum class SamplingMode : std::uint8_t {
    Thinking,
    NonThinking,
};

// Immutable model-owned values used when a request does not override a sampling field. Seed is
// deliberately excluded: it is an execution choice rather than a model recommendation.
struct SamplingPreset {
    float temperature       = 0.0F;
    std::int32_t top_k      = 0;
    float top_p             = 1.0F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;
};

struct ModelSamplingDefaults {
    SamplingPreset thinking;
    SamplingPreset non_thinking;

    [[nodiscard]] constexpr const SamplingPreset& for_mode(SamplingMode mode) const noexcept {
        return mode == SamplingMode::Thinking ? thinking : non_thinking;
    }
};

// Public request-side overrides. std::nullopt means "use the registered model/mode default";
// explicit zero remains a real override (including temperature=0 for exact argmax).
struct SamplingOverrides {
    std::optional<float> temperature;
    std::optional<std::int32_t> top_k;
    std::optional<float> top_p;
    std::optional<float> min_p;
    std::optional<float> presence_penalty;
    std::optional<float> frequency_penalty;
    std::optional<std::uint64_t> seed;
};

// Complete parameters after Engine resolution. Target runtimes consume only this type.
struct ResolvedSamplingParameters {
    float temperature       = 0.0F;
    std::int32_t top_k      = 0;
    float top_p             = 1.0F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;
    std::uint64_t seed      = 0;
};

enum class OutputChannel : std::uint8_t {
    Content,
    Reasoning,
};

struct StopString {
    std::string text;
    OutputChannel channel  = OutputChannel::Content;
    bool include_in_output = false;
};

struct StopPolicy {
    std::vector<TokenId> token_ids;
    std::vector<StopString> strings;
    bool include_model_defaults = true;
    bool publish_stop_token     = false;
};

// Cross-instance prefix reuse hint. A caller that observed a shared host-tier manifest for a
// prompt passes the manifest identity to another Engine owning the same tier. The hint is advisory:
// the target re-verifies it against the tier at execution and falls back to the cold path when the
// manifest is gone, the identity does not match, or the geometry does not fit this Engine.
struct PrefixReuseHint {
    std::uint64_t manifest_id  = 0;
    std::uint32_t frontier     = 0;
    std::uint32_t tp           = 0;
    std::uint32_t block_tokens = 64;

    [[nodiscard]] bool valid() const noexcept { return manifest_id != 0 && frontier > 0; }
};

struct ThinkingControlOptions {
    // Positive maximum accepted model-origin tokens while the thinking phase remains open.
    // Omitted means unlimited. Injected target-control tokens consume the total output budget but
    // not this model-origin budget.
    std::optional<std::uint32_t> budget;
};

struct ExecutionOptions {
    SamplingOverrides sampling;
    std::uint32_t requested_output_tokens = 0;
    bool allow_prefix_reuse               = true;
    PrefixReuseHint prefix_reuse_hint;
    ThinkingControlOptions thinking;
};

struct OutputOptions {
    bool raw                     = false;
    bool preserve_special_tokens = false;
};

// Kind of an output constraint. `source`/`choices` are owning payloads; unused kinds are carried
// verbatim. `OutputConstraintKind::None` disables any constraint. Tool-call structure is checked by
// the strict core scanner independently of grammar.
enum class OutputConstraintKind : std::uint8_t { None, ToolCall, Grammar, JsonObject, JsonSchema, Choice, Regex };

// Constrains generated content. `source`/`choices` are owning payloads; unused kinds are carried
// verbatim.
struct OutputConstraint {
    OutputConstraintKind kind = OutputConstraintKind::None;
    std::string source;
    std::vector<std::string> choices;

    [[nodiscard]] static OutputConstraint none() { return {}; }
    [[nodiscard]] static OutputConstraint tool_call() { return {OutputConstraintKind::ToolCall, {}, {}}; }

    bool operator==(const OutputConstraint&) const = default;
};

// Model-origin tool selection for one generation. Declarations live in `PromptOptions::tool_jsons`.
// `None` disables tool construction; `Required` requires a tool call; `Named` selects a single tool;
// `allowed_names` restricts the executable set; `parallel=false` forbids more than one call.
enum class ToolChoiceMode : std::uint8_t { Auto, None, Required, Named };

struct ToolChoice {
    ToolChoiceMode mode = ToolChoiceMode::Auto;
    std::string name;                              // selected tool for `Named`
    std::optional<std::vector<std::string>> allowed_names;
    bool parallel = true;

    bool operator==(const ToolChoice&) const = default;
};

struct RequestOptions {
    ExecutionOptions execution;
    StopPolicy stop;
    OutputOptions output;
    ToolChoice tool_choice;
    OutputConstraint constraint;
};

enum class MediaKind : std::uint8_t {
    Image,
    Video,
};

struct OwnedMedia {
    MediaKind kind = MediaKind::Image;
    std::vector<std::uint8_t> bytes;
    std::string media_type;
    std::string source_name;
};

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

// Lifecycle of a model-origin tool call. `Incomplete` output is an unmodified JSON prefix, not an
// executable call; protocol adapters own wire identifiers and incomplete-result projection.
enum class ToolCallStatus : std::uint8_t { InProgress, Complete, Incomplete };

// Model-origin structured tool output. Not a wire-format `ToolCall` (no id); adapters own ids.
struct GeneratedToolCall {
    std::string name;
    std::string arguments_json;
    ToolCallStatus status = ToolCallStatus::Complete;

    bool operator==(const GeneratedToolCall&) const = default;
};

// One declared tool exposed to the model, retained verbatim for contract checking.
struct ToolDeclaration {
    std::string name;
    std::string description;
    std::string parameters_json;   // JSON Schema object text; empty means unconstrained
    std::string definition_json;   // normalized full tool object as rendered to the template
    bool strict = false;

    bool operator==(const ToolDeclaration&) const = default;
};

// Tool contract shared by prompt rendering, the strict core scanner and (when built) tool grammar.
// `tools` are declared tools; `allowed_names`, when set, restricts executable names; `required`
// requires a tool call; `parallel=false` forbids more than one call.
struct ToolCallOutputContract {
    std::vector<ToolDeclaration> tools;
    bool required = false;
    std::optional<std::vector<std::string>> allowed_names;
    bool parallel = true;

    bool operator==(const ToolCallOutputContract&) const = default;
};

// Wire-independent conversation authority. Protocol adapters preserve these roles and their
// ordering; a target frontend owns any model-specific role lowering.
enum class ChatRole : std::uint8_t {
    System,
    Developer,
    User,
    Assistant,
    Tool,
};

enum class MessagePartKind : std::uint8_t {
    Text,
    Media,
};

struct MessagePart {
    MessagePartKind kind = MessagePartKind::Text;
    std::string text;
    OwnedMedia media;
};

struct ChatMessage {
    ChatRole role = ChatRole::User;
    std::vector<MessagePart> parts;
    std::string reasoning_content;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;
};

enum class ReasoningEffort : std::uint8_t {
    Low,
    Medium,
    XHigh,
};

struct ReasoningEffortCapabilities {
    bool low    = false;
    bool medium = false;
    bool xhigh  = false;
    std::optional<ReasoningEffort> default_effort;

    [[nodiscard]] constexpr bool supports(ReasoningEffort effort) const noexcept {
        switch (effort) {
        case ReasoningEffort::Low:
            return low;
        case ReasoningEffort::Medium:
            return medium;
        case ReasoningEffort::XHigh:
            return xhigh;
        }
        return false;
    }
};

struct PromptCapabilities {
    bool enable_thinking = false;
    ReasoningEffortCapabilities reasoning_effort;
};

struct PromptOptions {
    bool add_generation_prompt = true;
    bool enable_thinking       = true;
    std::optional<ReasoningEffort> reasoning_effort;
    bool preserve_thinking = false;
    bool add_vision_id     = false;
    std::vector<std::string> tool_jsons;
};

struct PromptInput {
    std::vector<ChatMessage> messages;
    PromptOptions options;
};

enum class RequestErrorKind : std::uint8_t {
    ContextLengthExceeded,
    MediaBudgetExceeded,
    Overloaded,
    QueueTimeout,
    Cancelled,
    Unavailable,
};

class OutputError final : public std::runtime_error {
public:
    explicit OutputError(std::string message) : std::runtime_error(std::move(message)) {}
};

class RequestError final : public std::invalid_argument {
public:
    RequestError(RequestErrorKind kind, std::string message)
        : std::invalid_argument(std::move(message)), kind_(kind) {}

    [[nodiscard]] RequestErrorKind kind() const noexcept { return kind_; }

private:
    RequestErrorKind kind_;
};

struct PromptSummary {
    std::uint32_t prompt_tokens = 0;
    bool has_media              = false;
};

struct PromptPreparationStats {
    double seconds                       = 0.0;
    double media_preprocess_seconds      = 0.0;
    double media_preprocess_work_seconds = 0.0;
    double tokenize_seconds              = 0.0;
    std::size_t media_items              = 0;
    std::size_t media_bytes              = 0;
    std::uint64_t raw_patches            = 0;
    std::uint64_t vision_tokens          = 0;
    std::size_t patch_bytes              = 0;
    std::size_t media_cache_hits         = 0;
    std::size_t media_cache_misses       = 0;
    std::size_t media_singleflight_waits = 0;
    std::size_t built_patch_bytes        = 0;
    std::size_t reused_patch_bytes       = 0;
};

struct MediaCacheSummary {
    std::size_t capacity_bytes       = 0;
    std::size_t live_capacity_bytes  = 0;
    std::size_t retained_bytes       = 0;
    std::size_t live_bytes           = 0;
    std::size_t entries              = 0;
    std::size_t inflight             = 0;
    std::size_t queued_tasks         = 0;
    std::size_t active_tasks         = 0;
    std::uint32_t preprocess_threads = 0;
    std::uint64_t hits               = 0;
    std::uint64_t misses             = 0;
    std::uint64_t singleflight_waits = 0;
    std::uint64_t evictions          = 0;
    std::uint64_t oversize_bypasses  = 0;
};

enum class FinishReason : std::uint8_t {
    None,
    OutputLimit,
    ContextCapacity,
    StopToken,
    StopString,
    Cancelled,
};

struct OutputDelta {
    OutputChannel channel = OutputChannel::Content;
    std::string text;
};

// Structured streaming event emitted by a target output session. `OutputDelta` carries channel
// text; the `ToolCall*` alternatives carry one model-origin tool call's lifecycle. Append-only:
// `ToolArgumentsDelta::text` pieces concatenate to the final `arguments_json`.
struct ToolCallStart {
    std::uint32_t index = 0;
    std::string name;
};

struct ToolArgumentsDelta {
    std::uint32_t index = 0;
    std::string text;
    // A complete parameter value has been decoded; protocols buffering parameters can flush here.
    bool parameter_complete = false;
};

struct ToolCallEnd {
    std::uint32_t index   = 0;
    ToolCallStatus status = ToolCallStatus::Complete;
};

using OutputEvent = std::variant<OutputDelta, ToolCallStart, ToolArgumentsDelta, ToolCallEnd>;

class OutputSink {
public:
    virtual ~OutputSink()                  = default;
    virtual void publish(OutputEvent event) = 0;
};

class CancellationView {
public:
    CancellationView() = default;
    explicit CancellationView(std::function<bool()> requested);

    [[nodiscard]] bool requested() const;

private:
    std::function<bool()> requested_;
};

// Deadline and cancellation apply to all host-side prompt preparation work. Empty values mean
// unbounded preparation.
struct PreparationControl {
    std::chrono::steady_clock::time_point deadline;
    CancellationView cancellation;
};

struct GenerationTimings {
    double prepare_seconds     = 0.0;
    double first_token_seconds = 0.0;
    double vision_seconds      = 0.0;
    double prefill_seconds     = 0.0;
    double decode_seconds      = 0.0;
    double total_seconds       = 0.0;
};

struct SpeculativeStats {
    SpeculativeBackend backend    = SpeculativeBackend::None;
    bool enabled                  = false;
    std::uint32_t draft_window    = 0;
    std::uint64_t rounds          = 0;
    std::uint64_t drafted_tokens  = 0;
    std::uint64_t accepted_tokens = 0;
    std::uint64_t fallback_steps  = 0;
    std::vector<std::uint64_t> accepted_per_position;
};

struct ThinkingBudgetStats {
    std::optional<std::uint32_t> configured_budget;
    // Model-origin tokens accepted while capped thinking remained open.
    std::uint32_t model_thinking_tokens = 0;
    // Complete tokenizer-derived target-control suffix committed by the Engine.
    std::uint32_t injected_tokens = 0;
    bool applied                  = false;
};

enum class PrefixReusePath : std::uint8_t {
    FullReset,
    AppendAtFrontier,
    RestoreTurnCheckpoint,
    RestoreResponseCheckpoint,
    BlockSnapshot,
};

// Diagnostic explanation of `PrefixReusePath`. A successful reuse reports which continuation state
// matched; a `FullReset` reports the dominant gate that discarded the retained sequence, so the
// request log can explain why a turn did not resume from the previous KV state.
enum class PrefixReuseReason : std::uint8_t {
    None = 0,
    ReusedFrontier,
    ReusedTurnCheckpoint,
    ReusedResponseCheckpoint,
    ReusedBlockSnapshot,
    ReuseDisabled,
    PromptNotReusable,
    NoRetainedSequence,
    FrontierEmpty,
    DflashFrontierMismatch,
    FrontierPrefixMismatch,
    CheckpointUnavailable,
    MtpTailHiddenInvalid,
    MtpCacheMissing,
    MtpKvTooShort,
    DflashCheckpointInvalid,
    HintRejected,
};

// First point where an incoming prompt stops matching a retained prefix. Captured only when a
// frontier/checkpoint match fails, so the request log can localize the divergence. The arrays hold
// a window of token ids starting at `window_begin` (centered on the divergence point); out-of-range
// entries are -1.
inline constexpr std::size_t kPrefixDivergenceWindow = 16;

struct PrefixDivergence {
    std::uint32_t frontier_index   = 0;
    std::uint32_t divergence_index = 0;
    bool tokens_matched            = true;
    std::uint32_t window_begin     = 0;
    std::array<std::int32_t, kPrefixDivergenceWindow> prompt_tokens{};
    std::array<std::int32_t, kPrefixDivergenceWindow> resident_tokens{};
};

struct GenerationResult {
    PromptSummary prompt;
    std::vector<TokenId> generated_token_ids;
    std::string content;
    std::string reasoning;
    std::uint32_t reasoning_tokens     = 0;
    FinishReason finish_reason         = FinishReason::None;
    std::uint32_t reused_prompt_tokens = 0;
    PrefixReusePath prefix_reuse_path  = PrefixReusePath::FullReset;
    PrefixReuseReason prefix_reuse_reason = PrefixReuseReason::None;
    PrefixDivergence prefix_divergence;
    // Structured model-origin tool calls collected by the core output session; only
    // `ToolCallStatus::Complete` entries are executable. `tool_calls` is drained from the session
    // independently of `content`; serve must not rescan `content`.
    std::vector<GeneratedToolCall> tool_calls;
    GenerationTimings timings;
    SpeculativeStats speculative;
    ThinkingBudgetStats thinking;
};

struct ArenaMemorySummary {
    std::size_t capacity_bytes  = 0;
    std::size_t used_bytes      = 0;
    std::size_t peak_used_bytes = 0;
};

struct MemorySummary {
    int device                                = 0;
    std::uint32_t max_context                 = 0;
    // Rotary regime as the target runtime resolved it. `effective_max_context` is the ceiling
    // `max_context` was admitted against; `yarn_mscale` is the rope-path cos/sin multiplier the
    // corrected frequency table carries (exactly 1 under `RopeMode::Native`).
    RopeMode rope_mode                        = RopeMode::Native;
    std::uint32_t effective_max_context       = 0;
    double yarn_mscale                        = 1.0;
    KvCapacityMode kv_capacity_mode           = KvCapacityMode::Explicit;
    std::uint32_t kv_capacity                 = 0; // Resolved page-aligned Main KV capacity.
    std::uint32_t kv_capacity_page_groups     = 0;
    std::uint32_t kv_capacity_max_page_groups = 0;
    // Effective device-resident Main KV token page slots after the planner's resident floor clamp,
    // and the logical token pages served from the pinned host tier. Inactive (device-only) routes
    // report `kv_device_page_groups == kv_capacity_page_groups` and zero host pages.
    std::uint32_t kv_device_page_groups       = 0;
    std::uint32_t kv_host_page_groups         = 0;
    // Pinned host slab bytes owned by the active-request KV host tier, and its cumulative page-out
    // (spill) and page-in (restore) counters for the Engine lifetime (not reset per request). All
    // fields are zero on the device-only path.
    std::size_t kv_host_bytes                 = 0;
    std::uint64_t kv_spill_count              = 0;
    std::uint64_t kv_restore_count            = 0;
    KvCacheStorage kv_cache                   = KvCacheStorage::BFloat16;
    ArenaMemorySummary weights;
    ArenaMemorySummary sequence;
    ArenaMemorySummary workspace;
    ArenaMemorySummary request_transient;
    std::size_t minimum_runtime_reservation_bytes = 0;
    std::size_t kv_capacity_increment_bytes       = 0;
    std::size_t runtime_reservation_bytes         = 0;
    std::size_t available_after_weights_bytes     = 0;
    std::size_t available_after_startup_bytes     = 0;
    std::size_t kv_capacity_headroom_bytes        = 0;
    std::size_t planned_slack_bytes               = 0;
    std::size_t workspace_logical_peak_bytes      = 0;
    std::size_t cuda_graph_allowance_bytes        = 0;
    // Graph residency measured on the primary rank, and per rank in `cuda_graph_device_bytes`. The
    // allowance above is a per-device budget, so every figure is per-device and none is a total to
    // be divided across ranks.
    std::size_t cuda_graph_observed_bytes         = 0;
    // Graph residency measured on the first peer rank (rank 1), and 0 at tp == 1. Retained for the
    // serving schema; the per-rank figures are in `cuda_graph_device_bytes`. Each rank captures its
    // OWN graph (the NCCL collectives are recorded as nodes in that rank's graph), and every rank
    // materializes the same per-class driver and NCCL module state against the same allowance.
    std::size_t cuda_graph_peer_observed_bytes    = 0;
    // Per-rank graph residency, indexed by rank; entries at or beyond `tp` are 0. This is the
    // authoritative per-device figure the load-summary table reports.
    std::array<std::size_t, 4> cuda_graph_device_bytes{};
    // Node count of one captured decode graph, 0 when graphs are disabled. Each rank captures its
    // own graph holding that rank's schedule plus its NCCL collective nodes, so this is the tp 1
    // node count plus the collective nodes, not a sum over ranks.
    std::size_t cuda_graph_node_count             = 0;
    std::size_t kv_payload_bytes                  = 0;
    // GDN (linear-attention) recurrent + convolution state for THIS device. At tp > 1 the head split
    // divides it by the tensor-parallel width, so it is reported separately from the rest of the
    // sequence arena.
    std::size_t gdn_state_bytes = 0;
    // The resident expert cache on THIS device: its slot payload bytes and the routing lookups it
    // has served. `expert_cache_miss_bytes` is the host bytes the miss path has read at least once.
    std::size_t expert_cache_bytes = 0;
    // The call-local decode scratch the resident slot bank stages its activation through. It is
    // device residency owned by the expert path, separate from the slot payload.
    std::size_t expert_scratch_bytes = 0;
    std::size_t expert_cache_pairs = 0;
    std::uint64_t expert_cache_hits = 0;
    std::uint64_t expert_cache_misses = 0;
    std::uint64_t expert_cache_miss_bytes = 0;
    // Experts and pairs a three-way decode call left to the host pool, and its cumulative compute
    // time in microseconds (0 when --expert-dma-share is 0 and the call never enters the CPU path).
    std::uint64_t expert_cpu_experts = 0;
    std::uint64_t expert_cpu_pairs = 0;
    double expert_cpu_microseconds = 0;
    // Routing-driven expert-tier rounds and slot swaps executed on this device (0 in resident mode
    // and whenever a static profile freezes the residency).
    std::uint64_t expert_tier_rounds = 0;
    std::uint64_t expert_tier_swaps  = 0;
    // Pinned host staging the expert miss path copies through, per device. It is host memory, not
    // device residency, so it is reported separately from the device arenas and from the process
    // RSS peak below.
    std::size_t expert_host_bytes = 0;
    // Process-wide peak resident host set. The artifact volumes are memory mapped, so this counts
    // the pages the process has actually touched (weights, PLE rows, the expert miss staging).
    std::size_t host_resident_bytes = 0;
};

// One row of the per-device memory table the load summary prints. At tp == 1 only `devices[0]` is
// meaningful. Every byte count is measured or planned for that device specifically -- nothing here
// is a model total divided by the tensor-parallel width.
struct DeviceMemoryReport {
    int device                              = -1;
    std::uint64_t weights_bytes             = 0; // this device's weight arena (its own shard)
    std::uint64_t kv_pool_bytes             = 0; // paged KV payload
    std::uint64_t gdn_state_bytes           = 0; // GDN recurrent + conv state
    std::uint64_t sequence_bytes            = 0; // whole persistent arena (KV + GDN + round state)
    std::uint64_t workspace_bytes           = 0; // workspace arena capacity
    std::uint64_t cuda_graph_bytes          = 0; // measured graph residency on THIS device
    std::uint64_t reserved_bytes            = 0; // weights + runtime reservation
    std::uint64_t free_after_startup_bytes  = 0;
    std::uint64_t total_bytes               = 0;
};

// Monotonic execution counters plus one boundary-consistent scheduler snapshot. Consumers derive
// interval throughput by subtracting two snapshots and dividing by their own monotonic wall time.
struct RuntimeStats {
    // Actual prompt tokens evaluated by prefill; resident prefix hits are excluded.
    std::uint64_t computed_prefill_tokens = 0;
    // Tokens committed by decode rounds; the first token emitted by prefill is excluded.
    std::uint64_t committed_decode_tokens = 0;
    // Decode batch executions and the sum of their batch sizes.
    std::uint64_t decode_rounds         = 0;
    std::uint64_t decode_row_rounds     = 0;
    std::uint32_t running_requests      = 0;
    std::uint32_t prefilling_requests   = 0;
    std::uint32_t decode_ready_requests = 0;
    std::uint32_t waiting_requests      = 0;
};

// Current memory on one tensor-parallel rank's device, from cudaMemGetInfo. `used_bytes` is
// `total_bytes - free_bytes`.
struct DeviceMemoryMetrics {
    int device                = -1;
    std::uint64_t total_bytes = 0;
    std::uint64_t free_bytes  = 0;
    std::uint64_t used_bytes  = 0;
};

// Occupancy of one paged KV pool. `capacity_pages` is the physical page-group count; `mapped_pages`
// belong to live sequences, `cached_pages` to the prefix cache, `free_pages` to neither. `page_bytes`
// is the byte size of one physical page across all storage planes.
struct KvPoolMetrics {
    std::uint32_t capacity_pages = 0;
    std::uint32_t mapped_pages   = 0;
    std::uint32_t cached_pages   = 0;
    std::uint32_t free_pages     = 0;
    std::uint64_t page_bytes     = 0;
};

// Pinned host-RAM KV tier. `pinned_bytes` is the allocation the tier took; `used_bytes` of it is
// occupied by block and snapshot slab data. `enabled` is false when the tier is off or its
// allocation failed.
struct HostCacheMetrics {
    bool enabled                      = false;
    std::uint64_t pinned_bytes        = 0;
    std::uint64_t used_bytes          = 0;
    std::uint32_t block_slab_count    = 0;
    std::uint32_t snapshot_slab_count = 0;
    // Lifetime count of enabled-tier allocations that returned no slab. Exhaustion recovered by
    // evicting an older slab is not a failure.
    std::uint64_t block_alloc_failures    = 0;
    std::uint64_t snapshot_alloc_failures = 0;
};

// Content-addressed prefix residency for a prompt's block-hash chain, read at a settled boundary.
// `device_frontier` is the longest prefix this Engine's local block tree holds device-resident;
// `manifest_frontier` is the longest prefix the shared host tier has a live manifest for, with the
// manifest id. Both are 64-token aligned; a probe copies these values and holds no reference to
// the index or the tier.
struct PrefixProbe {
    std::uint32_t device_frontier = 0;   // longest local resident prefix, 64-token aligned
    std::uint32_t manifest_frontier = 0; // longest shared manifest prefix
    std::uint64_t manifest_id = 0;
    std::uint32_t block_tokens = 64;
};

// Boundary-consistent capacity view of one Engine: the text KV pool's physical page counts, the
// scheduler's active/pending counts, and the startup-fixed execution facts. `recent_prefill_tps`
// is tokens evaluated over seconds for the most recent completed prefill, 0.0 with no sample.
struct CapacitySnapshot {
    std::uint32_t free_pages = 0;
    std::uint32_t total_pages = 0;
    std::uint32_t active_requests = 0;
    std::uint32_t pending_requests = 0;
    std::uint32_t max_concurrency = 1;
    std::uint32_t max_context = 0;
    std::uint32_t prefill_chunk = 0;
    double recent_prefill_tps = 0.0;
};

// Hybrid prefix cache residency. Device snapshot slots are the on-device state images; the host
// tier carries demoted blocks and state images.
struct PrefixCacheMetrics {
    bool enabled                             = false;
    std::uint32_t device_snapshot_slots      = 0;
    std::uint32_t device_snapshot_slots_used = 0;
    HostCacheMetrics host;
};

// Per-Engine row inside a multi-instance pool. Counters are cumulative for the process lifetime;
// `committed_tokens` is committed decode tokens (the same counter as
// `RuntimeStats::committed_decode_tokens`), `prefix_hit_tokens` counts prompt tokens reused through
// any prefix path, and `manifest_restore_tokens` counts prompt tokens restored through a routed
// cross-instance manifest hint. Gauges are the instance's latest boundary reading.
struct InstanceMetrics {
    std::uint32_t free_kv_pages = 0;
    std::uint32_t active_requests = 0;
    std::uint32_t pending_requests = 0;
    std::uint64_t prefix_hit_tokens = 0;
    std::uint64_t manifest_restore_tokens = 0;
    std::uint64_t committed_tokens = 0;
};

// Live resource metrics for the serving /metrics endpoint: a boundary-consistent snapshot. This is
// not a performance ledger; throughput is derived by consumers from RuntimeStats as usual.
// `instances` carries one row per Engine in a multi-instance pool, in instance order; a single
// Engine reports it empty. The aggregate fields above are the pool-wide reading.
struct MetricsSnapshot {
    RuntimeStats scheduler;
    std::vector<DeviceMemoryMetrics> devices;
    KvPoolMetrics main_kv;    // text KV pool (always present)
    KvPoolMetrics backend_kv; // MTP/DFlash KV pool; zero when the backend has none
    PrefixCacheMetrics prefix_cache;
    std::vector<InstanceMetrics> instances;
};

struct LoadSummary {
    int tp = 1;
    std::array<DeviceMemoryReport, 4> devices{};
    // Rotary regime resolved at construction. `effective_max_context` is the ceiling `max_context`
    // was validated against (the variant's native capacity under `RopeMode::Native`,
    // `yarn_origin * yarn_factor` under `RopeMode::Yarn`); `yarn_mscale` is the rotary cos/sin
    // multiplier the YaRN table carries and is exactly 1 under Native.
    RopeMode rope_mode                    = RopeMode::Native;
    double yarn_factor                    = 0.0;
    std::uint32_t yarn_origin             = 0;
    std::uint32_t effective_max_context   = 0;
    double yarn_mscale                    = 1.0;
    std::string target;
    std::string model_id;
    std::string weights_id;
    double load_seconds                = 0.0;
    double upload_seconds              = 0.0;
    std::uint64_t artifact_bytes_read  = 0;
    std::uint64_t host_to_device_bytes = 0;
    std::uint64_t peak_staging_bytes   = 0;
    std::size_t tensor_count           = 0;
    std::size_t resource_count         = 0;
};

} // namespace ninfer
