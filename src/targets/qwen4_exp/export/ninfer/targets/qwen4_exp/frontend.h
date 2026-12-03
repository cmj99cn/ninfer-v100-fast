#pragma once

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "runtime/contract/types.h"
#include <ninfer/types.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::targets::qwen4_exp {

struct FrontendOptions {
    bool vision_enabled                    = false;
    std::uint32_t max_context              = 2048;
    std::size_t media_cache_bytes          = kDefaultMediaCacheBytes;
    std::size_t media_live_bytes           = kDefaultMediaLiveBytes;
    std::uint32_t media_preprocess_threads = 0;
};

struct FrontendResourcePlan {
    artifact::ObjectHandle tokenizer_json;
    artifact::ObjectHandle tokenizer_config_json;
    artifact::ObjectHandle chat_template_jinja;
    artifact::ObjectHandle generation_config_json;
    artifact::ObjectHandle preprocessor_config_json;
    artifact::ObjectHandle video_preprocessor_config_json;
};

struct FrontendResources {
    std::string tokenizer_json;
    std::string tokenizer_config_json;
    std::string chat_template_jinja;
    std::string generation_config_json;
    std::string preprocessor_config_json;
    std::string video_preprocessor_config_json;
};

struct PreparedPromptData {
    std::vector<TokenId> token_ids;
    std::vector<std::uint64_t> block_hashes;
    bool starts_in_reasoning = false;
    // Tool declarations used to render the prompt, retained verbatim for the SAME strict tool
    // contract in `make_output_session`. Empty for `prepare_tokens`.
    std::vector<std::string> tool_jsons;
};

class PreparedPrompt {
public:
    PreparedPrompt() noexcept;
    ~PreparedPrompt();
    PreparedPrompt(PreparedPrompt&&) noexcept;
    PreparedPrompt& operator=(PreparedPrompt&&) noexcept;

    PreparedPrompt(const PreparedPrompt&)            = delete;
    PreparedPrompt& operator=(const PreparedPrompt&) = delete;

    [[nodiscard]] PromptSummary summary() const;
    [[nodiscard]] PromptPreparationStats preparation_stats() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept;

private:
    explicit PreparedPrompt(std::unique_ptr<PreparedPromptData> data) noexcept;
    std::unique_ptr<PreparedPromptData> data_;

    friend class Frontend;
    friend class PreparedPromptAccess;
};

// One round's published output. A flat event stream; `OutputDelta` keeps channel text.
using PublishedOutput = std::vector<OutputEvent>;

class OutputSession {
public:
    OutputSession() noexcept;
    ~OutputSession();
    OutputSession(OutputSession&&) noexcept;
    OutputSession& operator=(OutputSession&&) noexcept;

    OutputSession(const OutputSession&)            = delete;
    OutputSession& operator=(const OutputSession&) = delete;

    [[nodiscard]] runtime::OutputDecision preview(std::span<const TokenId> tokens,
                                                   std::uint32_t budget_remaining,
                                                   FinishReason limit_reason);
    [[nodiscard]] std::uint32_t
    model_token_budget_remaining(std::uint32_t total_budget_remaining) const noexcept;
    [[nodiscard]] std::span<const TokenId> pending_control_tokens() const noexcept;
    // Accept the exact tokenizer-derived control span and close the thinking phase. This preview
    // is transactional like `preview`: nothing is published until `commit_preview`.
    [[nodiscard]] runtime::OutputDecision preview_control(std::span<const TokenId> tokens,
                                                          std::uint32_t total_budget_remaining);
    void validate_generation_capacity(std::uint32_t effective_output_tokens) const;
    [[nodiscard]] ThinkingBudgetStats thinking_stats() const noexcept;
    [[nodiscard]] runtime::OutputDecision preview_terminal(FinishReason reason);
    // Publish this round's events transactionally. Already-published events are never retracted.
    [[nodiscard]] PublishedOutput commit_preview();
    // Drop this round's preview without appending anything or leaving residual state.
    void discard_preview();
    // True when a grammar session constrains this request. Raw output and `ToolChoice::None`
    // without a standalone output constraint are unconstrained.
    [[nodiscard]] bool constrained() const noexcept;
    // Number of uint32 words in one token mask: `(vocab + 31) / 32`.
    [[nodiscard]] std::size_t grammar_mask_words() const noexcept;
    // Fill `words` with `(drafts.size() + 1) * grammar_mask_words()` entries. Temporary lookahead
    // advances only a rolled-back copy; caller-visible grammar state is not mutated. `words` is not
    // retained. `drafts` are hypothetical next tokens; only `accept(accepted_prefix)` mutates.
    [[nodiscard]] std::uint32_t grammar_masks(std::span<const TokenId> drafts,
                                              std::span<std::uint32_t> words);
    // Drain completed model-origin tool calls accumulated by committed previews.
    [[nodiscard]] std::vector<GeneratedToolCall> take_tool_calls();
    // Request-local output/tool error. Empty when no output error is pending.
    [[nodiscard]] std::optional<std::string> output_error() const noexcept;
    // The strict tool contract (same declarations used to render + `ToolChoice`). Empty when
    // `raw=true` or `ToolChoice::None`.
    [[nodiscard]] const ninfer::ToolCallOutputContract& tool_contract() const noexcept;
    [[nodiscard]] bool tool_enabled() const noexcept;
    [[nodiscard]] std::uint32_t reasoning_tokens() const;

private:
    class Impl;
    explicit OutputSession(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend class Frontend;
};

class Frontend {
public:
    Frontend() noexcept;
    Frontend(const Frontend&);
    Frontend& operator=(const Frontend&);
    Frontend(Frontend&&) noexcept;
    Frontend& operator=(Frontend&&) noexcept;
    ~Frontend();

    [[nodiscard]] PreparedPrompt prepare(PromptInput input,
                                         const PreparationControl& control = {}) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input,
                                             const PreparationControl& control = {}) const;
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
                                                bool allow_prefix_identity = true) const;
    [[nodiscard]] PromptCapabilities prompt_capabilities() const noexcept;
    [[nodiscard]] MediaCacheSummary media_cache_summary() const;
    [[nodiscard]] OutputSession make_output_session(const PreparedPrompt& prompt,
                                                     const StopPolicy& caller_stop,
                                                     const OutputOptions& output = {},
                                                     const ninfer::ToolChoice& tool_choice = {},
                                                     const ninfer::OutputConstraint& constraint = {},
                                                     const ThinkingControlOptions& thinking = {}) const;
    [[nodiscard]] const StopPolicy& default_stop_policy() const noexcept;

private:
    class Impl;
    explicit Frontend(std::shared_ptr<const Impl> impl) noexcept;
    std::shared_ptr<const Impl> impl_;

    friend Frontend make_frontend(const FrontendResources& resources, FrontendOptions options);
};

class PreparedPromptAccess {
public:
    [[nodiscard]] static const PreparedPromptData& view(const PreparedPrompt& prompt);
    [[nodiscard]] static PreparedPromptData take(PreparedPrompt&& prompt);
};

[[nodiscard]] Frontend make_frontend(const FrontendResources& resources, FrontendOptions options);

[[nodiscard]] FrontendResourcePlan bind_frontend_resources(artifact::Binder& binder);
[[nodiscard]] FrontendResources take_frontend_resources(artifact::MaterializedArtifact& materialized,
                                                        const FrontendResourcePlan& plan);

} // namespace ninfer::targets::qwen4_exp
